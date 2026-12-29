"""Approach layouts diagnosed on March 6. Lane zero is on the right."""
from math import dist

# Right-only, through (including shared right where no pocket), left-only.
# Lengths in the plan are physical, with flares only on the last 210 m of long arms.
APPROACH = {
    # 26 south entry. Reserve the two inner lanes for the circulating road.
    "59604029_4f": (0,1,2),
    # 15 southbound/northbound. Two parallel turns on each arterial approach.
    "392513633_1f": (0,3,2), "392513646_10f": (0,3,2), "490859791_8f": (0,3,1),
    # 20 split the two feeds towards 2 and separate the opposite left.
    "392518870_2b": (1,2,0), "490859775_1f": (0,3,1), "59604043_13f": (2,2,0),
    # 14. Heavy left from 10, heavy right from 5.
    "490859775_5f": (1,2,1), "490859783_11f": (0,3,2),
    "59604041_9f": (0,3,1), "59604043_8f": (0,3,1),
    # 10 and 11. Protect left queues, preserve receiving capacity at the next arm.
    "126868349_12b": (0,2,1), "126868349_9f": (0,2,1),
    "59604041_19f": (0,3,1), "795679648_9f": (0,3,1),
    "149907396_9f": (2,2,1), "490857808_7f": (0,2,2), "795679728_7f": (0,2,1),
    "490857842_5f": (0,3,1), "795679897_7b": (1,2,1),
    # 17 and 9. Maintain three lanes for the dominant through platoon.
    "490857805_8f": (0,3,1), "490857805_21f": (0,3,1),
    # 30 and 34. Separate short cross-street queues from the through axis.
    "149913630_3f": (1,2,0), "149913630_5b": (0,2,1), "721086972_10f": (0,1,2),
    "149913630_3b": (1,2,1), "392513633_9f": (0,3,1),
    "392518815_10f": (0,2,1), "976870007_2f": (0,3,1),
    # 23. Long queues on both approaches from the southern boundary.
    "126868348_23f": (1,2,1), "126868349_3b": (0,2,1), "59604031_4b": (0,2,1),
    "490859775_18f": (0,2,1),
    # 28, 21, 33, 19, 2 and 29.
    "490859791_5f": (0,3,1), "149913627_12f": (0,2,1), "149913627_12b": (0,2,1),
    "228364808_8b": (0,2,1), "976870001_1b": (0,2,1), "976870003_3f": (2,1,1),
    "392518824_3f": (0,2,1), "392518824_8f": (0,2,1), "392518870_6b": (0,2,1),
    "490859775_10f": (0,3,1), "59604043_6f": (0,3,1),
    "59604044_8f": (0,3,1),
}


def flare(roads, nodes):
    expanded = []
    for e in roads:
        key = e["id"]
        if key=="392513740_5f":
            # After junction contraction this exit has exactly the same geometry
            # and terminal nodes as the three lanes of 973299351_3f at site 24.
            continue
        if key=="402980894_4f":
            # Auxiliary receiving lane from the east up to the section.
            # The outbound road after the taper keeps its two mapped lanes.
            e = dict(e,lanes=3)
        if e["way"] == "392518838":
            # 46 m two-way link interrupts the two lanes each way between 2 and 33.
            e["lanes"] = 2
        if key in APPROACH:
            if e["metres"] > 350 and sum(APPROACH[key])>e["lanes"]:
                seq = e["geom"]
                sofar = 0
                for j in range(len(seq)-1,0,-1):
                    a,b = nodes[seq[j]],nodes[seq[j-1]]
                    length = dist(a,b)
                    if sofar+length>=210:
                        n = "flare_"+key
                        nodes[n] = tuple(x+(y-x)*(210-sofar)/length for x,y in zip(a,b))
                        expanded.append(dict(e,id="lead_"+key,geom=seq[:j]+[n],metres=e["metres"]-210))
                        e = dict(e,geom=[n]+seq[j:],metres=210)
                        break
                    sofar += length
            e = dict(e, lanes=sum(APPROACH[key]))
        expanded.append(e)
    return expanded


def pairs(e, dest, through, left, count):
    m,n = e["lanes"],dest["lanes"]
    # North mouth of the oval. The right turn from the east lands on
    # the auxiliary lane. Circulating traffic can leave on two separate lanes.
    key = e["id"],dest["id"]
    # South exit of the oval. Keep both exits, but only the inner lane
    # continues around the oval. Otherwise an outer circulating vehicle
    # crosses the adjacent exiting stream immediately after the 9 m merge.
    if key==("150353484_4f","150353484_11f"):
        return [(1,1)]
    if key==("272966678_10f","402980894_4f"):
        return [(0,0)]
    if key==("150353484_16f","402980894_4f"):
        return [(0,1),(1,2)]
    if key==("272966678_10f","150353484_19f"):
        return [(1,0),(2,1)]
    if key==("150353484_16f","150353484_19f"):
        return [(1,1)]
    right,straight,inner = APPROACH.get(e["id"], (0,m,0))
    if through:
        k = min(straight,n)
        offset = min(n-k,APPROACH.get(dest["id"], (0,n,0))[0])
        return zip(range(right,right+k),range(offset,offset+k))
    count = min(m,n,(inner if left else right) or count)
    if left:
        return zip(range(m-count,m),range(n-count,n))
    return zip(range(count),range(count))
