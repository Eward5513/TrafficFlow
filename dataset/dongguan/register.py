"""Road-pattern registration only. Never reads vehicle records or decides site IDs."""
import csv
import io
import math
import os
from collections import defaultdict
from itertools import combinations

import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass, gaussian_filter, label
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from .common import AUDIT, LPR, check, digest, event, read, save, stage, table, write
from .roads import STREETS, TOWN_REFERENCE

IMAGE = LPR / "intersection_map.png"
# Local east/north tangent approximation in metres, around the town search centre.
ORIGIN = np.array([113.973, 23.027])
SCALE = np.array([102500., 110745.])
PIXEL = np.array([597., 461.])
FOLDER = AUDIT / "registration"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pixels():
    rgb = np.asarray(Image.open(IMAGE).convert("RGB"), dtype=int)
    r, g, b = rgb.transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    roi = (x > 60) & (x < 1110) & (y > 90) & (y < 760) & ~(
        ((x < 285) & (y > 645)) | ((x > 850) & (y > 650)))
    red, _ = label(roi & (r > 175) & (g < 75) & (b < 75))
    areas = np.bincount(red.ravel())
    dots = np.flatnonzero((areas >= 55) & (areas <= 180))
    centers = np.array(center_of_mass(red > 0, red, dots))[:, ::-1]
    annotations = rows(AUDIT / "label_readings.csv")
    ids = [item["intersection_id"] for item in annotations]
    hints = np.array([[float(item["x_hint"]), float(item["y_hint"])] for item in annotations])
    distance, index = cKDTree(centers).query(hints)
    check(max(distance) < 3 and len(set(index)) == len(ids) == len(dots), "Review red marker selection")
    check(sorted(ids) == read(AUDIT / "totals.json")["ids"] == read(AUDIT / "auxiliary.json")[
        "distance"]["columns"] == read(AUDIT / "auxiliary.json")["distance"]["rows"], "Site sets differ")
    blue = np.argwhere(roi & (b-r > 70) & (b-g > 40) & (b > 110))[:, ::-1]
    return ids, centers[index], blue


def roads(window):
    coords = {key: (np.array(val)-ORIGIN)*SCALE for key, val in window["coordinates"].items()}
    links, neighbours, segments, samples, major = defaultdict(set), defaultdict(set), [], [], []
    for key, way in window["ways"].items():
        h = way["tags"]["highway"]
        if h not in STREETS:
            continue
        main = h.split("_")[0] in {"primary", "secondary", "tertiary", "trunk", "motorway"}
        for a, b in zip(way["nodes"], way["nodes"][1:]):
            if a not in coords or b not in coords or a == b:
                continue
            for i, j in [(a, b), (b, a)]:
                links[i].add(key)
                neighbours[i].add(j)
            start, end = coords[a], coords[b]
            segments.append((start, end, main))
            pts = np.linspace(start, end, max(2, math.ceil(np.linalg.norm(start-end)/5)+1))
            samples.append(pts)
            if main:
                major.append(pts)
    return coords, links, neighbours, segments, np.vstack(samples), np.vstack(major)


def design(xy):
    return np.column_stack(((xy-PIXEL)*[1., -1.], np.ones(len(xy))))


def initial(xy, reference, main):
    # Correlate the road masks around the published town extent. No target
    # location, flow, distance-matrix entry or presumed ordered ID is fitted.
    def mask(points):
        grid = np.zeros((851, 851), dtype="float32")
        ij = np.rint(points/20).astype(int) + 425
        grid[ij[:, 1], ij[:, 0]] = 1
        return grid

    field = gaussian_filter(mask(reference) + 1.5*mask(main), 1.65)
    best = []
    for sx in np.arange(9.6, 11.81, 0.2):
        for ratio in (0.92, 0.96, 1., 1.04, 1.08):
            sy = sx*ratio
            m = mask(xy[:, :2] * [sx, sy])
            corr = fftconvolve(field, m[::-1, ::-1], mode="same")[365:486, 365:486]
            j, i = np.unravel_index(corr.argmax(), corr.shape)
            best.append((float(corr[j, i]/m.sum()), sx, sy, int(i-60)*20, int(j-60)*20))
    score, sx, sy, tx, ty = max(best)
    return np.array([[sx, 0], [0, sy], [tx, ty]]), sorted(best, reverse=True)[:6]


def refine(xy, initial_fit, tree):
    fit = initial_fit.copy()
    for width in (80., 45., 25., 15.):
        for _ in range(35):
            dist, idx = tree.query(xy @ fit)
            w = (1/(1+(dist/width)**2))[:, None]
            updated = np.linalg.lstsq(xy*w, tree.data[idx]*w, rcond=None)[0]
            change = np.max(abs(xy @ (updated-fit)))
            fit = updated
            if change < .015:
                break
    return fit


def errors(points, tree):
    dist = tree.query(points)[0]
    return dict(n=len(dist), median_m=float(np.median(dist)), p90_m=float(np.percentile(dist, 90)),
                within_30m=float(np.mean(dist <= 30)), within_60m=float(np.mean(dist <= 60)))


def candidates(ids, positions, window, graph):
    coords, links, neighbours = graph[:3]
    signals = {k for k, t in window["points"].items() if t.get("highway") == "traffic_signals"}
    options = sorted({k for k, arms in neighbours.items() if len(arms) >= 3} | signals)
    result = []
    for site, point in zip(ids, positions):
        for dist, key in sorted((np.linalg.norm(point-coords[k]), k) for k in options):
            if dist > 150:
                break
            tags = [window["ways"][w]["tags"] for w in sorted(links[key])]
            bearings = sorted(round(math.degrees(math.atan2(*(coords[n]-coords[key]))) % 360)
                              for n in neighbours[key])
            x, y = window["coordinates"][key]
            result.append(dict(intersection_id=site, residual_m=round(dist, 1), node=key, lon=x, lat=y,
                 signal=key in signals, bearings=" ".join(map(str, bearings)),
                 roads=" / ".join(sorted({t.get("name", t.get("ref", "?")) for t in tags})),
                 highway=" ".join(sorted({t["highway"] for t in tags})),
                 ways=" ".join(sorted(links[key]))))
    table(FOLDER / "nearby.csv", result)


def plot(ids, positions, segments, blue):
    os.environ["MPLCONFIGDIR"] = os.path.join(os.environ["TMPDIR"], "mpl")
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    def render(ax, center, dx, dy):
        for flag, color, lw in [(False, "#bcc4cc", 0.8), (True, "#183c53", 1.4)]:
            ax.add_collection(LineCollection([(a,b) for a,b,main in segments if main == flag
                              and abs((a[0]+b[0])/2-center[0]) < dx+650
                              and abs((a[1]+b[1])/2-center[1]) < dy+650], colors=color, lw=lw))
        near = blue[np.all(abs(blue-center)<[dx, dy], axis=1)]
        ax.scatter(*near.T, s=2, alpha=0.25, color="#00adaa", linewidths=0)
        for key, (x,y) in zip(ids, positions):
            if abs(x-center[0]) < dx and abs(y-center[1]) < dy:
                ax.plot(x, y, marker="+", markersize=12, mew=1.7, color="#cb2f06")
                ax.annotate(key, (x,y), xytext=(4,6), textcoords="offset points", weight="bold",
                            color="#ad2b13", bbox=dict(fc="white", ec="none", alpha=0.77, pad=.4))
        ax.set(xlim=(center[0]-dx, center[0]+dx), ylim=(center[1]-dy, center[1]+dy), aspect="equal")
        ax.tick_params(labelsize=7)
    for page in range(4):
        fig = Figure(figsize=(16, 11.5), dpi=110)
        if not page:
            render(fig.subplots(), [0,0], 5900, 4300)
        else:
            for i, ax in enumerate(fig.subplots(3, 4).flat, start=12*(page-1)):
                if i < len(ids):
                    render(ax, positions[i], 320, 280)
                    ax.set_title("ID " + ids[i])
                else:
                    ax.set_visible(False)
        fig.suptitle("Hengli   |   grey / navy: OSM streets   •   teal: figure road samples   •   red: projected markers")
        fig.text(.05,.012, "Relative east and north (m)   |   Qi, Rao & Wu, UrbanLPR (CC BY 4.0)   |   © OpenStreetMap contributors, ODbL 1.0")
        fig.tight_layout(rect=[0,.025,1,.99])
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        save(FOLDER / f"alignment_{page}.png", buffer.getvalue())
        fig.clear()


def main():
    ids, centers, blue = pixels()
    window = read(AUDIT / "window.json")
    graph = roads(window)
    tree = cKDTree(graph[4])
    # Hold out road pixels around all marked locations throughout the fit.
    dist, index = cKDTree(centers).query(blue)
    train, held = design(blue[dist > 22]), design(blue[dist <= 22])
    init, peaks = initial(train, graph[4], graph[5])
    event("register", peak=peaks[0])
    fit = refine(train[::3], init, tree)
    markers = design(centers)
    positions = markers @ fit
    check(np.linalg.det(fit[:2]) > 0, "Orientation")
    shifts = {}
    for x,y in [(250,0),(-250,0),(0,250),(0,-250)]:
        shifts[f"{x},{y}"] = errors(held @ fit + [x,y], tree)
    stability = []
    for k in range(4):
        quadrant = (train[:,0] >= 0).astype(int) + 2*(train[:,1] >= 0)
        subfit = refine(train[quadrant != k][::4], fit, tree)
        stability.append(np.linalg.norm(markers @ (subfit-fit), axis=1))
    records = []
    for i, (key, pixel, position) in enumerate(zip(ids, centers, positions)):
        local = design(blue[(dist <= 22) & (index == i)]) @ fit
        x, y = position/SCALE + ORIGIN
        records.append(dict(intersection_id=key, x_px=round(pixel[0],2), y_px=round(pixel[1],2),
                 estimated_lon=round(x,7), estimated_lat=round(y,7),
                 max_refit_shift_m=round(max(np.array(stability)[:,i]),2), **errors(local, tree)))
    table(FOLDER / "markers.csv", records)
    lookup = {(r["intersection_id"], r["intersection_id_y"]):float(r["distance/m"])
              for r in rows(LPR / "distance.csv")}
    pairs = []
    for i,j in combinations(range(len(ids)), 2):
        length = float(np.linalg.norm(positions[i]-positions[j]))
        source = lookup[ids[i], ids[j]]
        pairs.append(dict(a=ids[i], b=ids[j], published_m=source, chord_m=round(length,1),
                          published_minus_chord_m=round(source-length,1)))
    table(FOLDER / "distances.csv", pairs)
    candidates(ids, positions, window, graph)
    qc = dict(image=digest(IMAGE), origin=ORIGIN.tolist(), metres_per_degree=SCALE.tolist(),
              reference=TOWN_REFERENCE, pixel_origin=PIXEL.tolist(), affine=fit.tolist(), peaks=peaks,
              expression="[x-597,461-y,1] @ affine = metres east,north (approximate)",
              train=errors(train @ fit, tree), held_out_22px=errors(held @ fit, tree), shifted_controls=shifts,
              distance_rank_correlation=float(spearmanr([p["published_m"] for p in pairs],
                  [p["chord_m"] for p in pairs]).statistic),
              shortfalls_gt_100m=sum(p["published_minus_chord_m"] < -100 for p in pairs))
    write(FOLDER / "fit.json", qc)
    plot(ids, positions, graph[3], design(blue) @ fit)


if __name__ == "__main__":
    with stage("register"):
        main()
