"""Interpret the paired results from sealed inputs without recomputing model outputs."""
from statistics import mean

from . import ARMS, FREQ, GROUPS, MAIN, SEEDS, SPEC, SPLITS, check, read, rows


def conclusions(lines, table, results, effects, locked):
    val, test = (MAIN+"/"+split for split in SPLITS)
    closest = min(ARMS, key=lambda a: locked[a]["mean"])
    pair = closest+"E"

    def average(key, p):
        return mean(effects[f][key][p]["delta"] for f in FREQ)

    def wins(key, p):
        return [f for f in FREQ if effects[f][key][p]["delta"] < 0]

    lines.extend(["## 哪些改动有帮助", "",
        f"验证平均差最小的是 {closest}，四频中有 {len(wins(val, pair))} 个频率优于 E。"
        f"每个频率再拆成五次配对抽样，验证的 20 对里有 "
        f"{sum(x < 0 for f in FREQ for x in effects[f][val][pair]['seeds'])} 对改善，"
        f"测试有 {sum(x < 0 for f in FREQ for x in effects[f][test][pair]['seeds'])} 对改善。"
        "这些抽样共享训练权重。以下先按验证结果判断结构，再用测试检查方向。", ""])
    table("改变|对照|验证 Δ|验证改善频率|测试 Δ|测试改善频率", [
        [what, label, average(val, p), "、".join(wins(val, p)) or "无",
         average(test, p), "、".join(wins(test, p)) or "无"]
        for what, label, p in (("整表改用 MLP", "B−A", "BA"), ("保留 S 后改用 MLP", "D−C", "DC"),
                                ("线性层增加 S", "C−A", "CA"), ("MLP 增加 S", "D−B", "DB"))])
    lines.extend([
        f"以 30min 为例，MLP 在两种均值设计下的验证差为 {effects['30min'][val]['BA']['delta']:+.6f} 和 "
        f"{effects['30min'][val]['DC']['delta']:+.6f}。给线性层增加 S 时，验证与测试均值"
        f"{'方向相反' if average(val, 'CA') * average(test, 'CA') < 0 else '方向一致'}。"
        f"交互差 (D−C)−(B−A) 在验证为 {average(val, 'DCAB'):+.6f}，测试为 {average(test, 'DCAB'):+.6f}。"
        f"负值表示保留 S 时改用 MLP 更有利。1h 验证为 {effects['1h'][val]['DCAB']['delta']:+.6f}，"
        "说明解读四频均值时也要看单频方向。交互项的相对分母可能很小，判断以绝对差为主。", "",
        "**验证退化而测试接近的单格**", "",
        "下列单格的验证差超过 +0.020，测试差回到 +0.020 以内。单格不改变预先锁定的四频判断。", ""])
    near = [[f, a, effects[f][val][a+"E"]["delta"], effects[f][test][a+"E"]["delta"]]
            for f in FREQ for a in ARMS
            if effects[f][val][a+"E"]["delta"] > SPEC["review_max"] >= effects[f][test][a+"E"]["delta"]]
    if near:
        table("频率|组|验证 Δ|测试 Δ", near)
    else:
        lines.extend(["本批没有符合条件的单格。", ""])

    def contribution(axis, group):
        entries = [next(r for r in effects[f][val][pair][axis] if r["group"] == group) for f in FREQ]
        return f'占 {mean(r["share"] for r in entries):.2%} 的点，贡献 {mean(r["contribution"] for r in entries):+.6f}'

    def sensitivity(a, i):
        return mean(results[f][a][val]["sensitivity"][0][0][i] for f in FREQ)

    lines.extend([f"**{closest} 与 E 的差距集中在哪里**", "",
        f"验证集四频等权，高流道路{contribution('level', 'high')}。按另一个维度看，末步观测流入非零的样本"
        f"{contribution('observed', 'positive')}。两种切片有交集，贡献不能相加。"
        f"五次预测均值相对真值的绝对偏差从 E 的 {sensitivity('E', 0):.6f} 变为 {sensitivity(closest, 0):.6f}，"
        f"采样间预测方差从 {sensitivity('E', 3):.6f} 变为 {sensitivity(closest, 3):.6f}。"
        "前者刻画平均预测的偏离，后者刻画换一次观测的波动。MAE 无法按这两项相加分解。", ""])
    table("切分|组减 E|四频平均差最小的日期|当天 Δ|四频平均差最大的日期|当天 Δ", [
        [split, a, lo, daily[lo], hi, daily[hi]]
        for split in SPLITS for a in ARMS
        for daily in [daily_effect(effects, MAIN+"/"+split, a+"E")]
        for lo, hi in [(min(daily, key=daily.get), max(daily, key=daily.get))]])


def daily_effect(effects, key, pair):
    by_freq = [{r["group"]: r["delta"] for r in effects[f][key][pair]["date"]} for f in FREQ]
    check(all(d.keys() == by_freq[0].keys() for d in by_freq), "date support across frequencies")
    return {day: mean(d[day] for d in by_freq) for day in sorted(by_freq[0])}


def physical_checks(study, lines, table):
    lines.extend(["### 守恒和取值范围", "",
        "主角色按种子、频率等权，列出守恒残差的绝对均值。负值和低于当前观测的比例单看投影后流入，"
        "缺口为全部违规点中平均少报的车数。守恒投影使收支接近平衡，仍会出现负值和低于观测的预测。"
        "正式评分保留原输出，未做截零或取整。", ""])
    records = []
    for a in GROUPS:
        by_draw = {}
        for f in FREQ:
            for r in read(study.part("score", a, f)/"diagnostics.json"):
                if r["role"] == MAIN:
                    key = (f, r["split"], r["output"], r["seed"])
                    check(key not in by_draw, key)
                    by_draw[key] = r
        for sp in SPLITS:
            raw, final = ([by_draw[f, sp, out, seed] for f in FREQ for seed in SEEDS] for out in ("raw", "final"))
            gaps = [r["below_observed_inflow"] for r in final]
            count = sum(g["count"] for g in gaps)
            missing = sum(g["count"]*g["mean_when_violated"] for g in gaps if g["count"])
            records.append([sp, a, mean(r["conservation_mae"] for r in raw),
                            f'{mean(r["conservation_mae"] for r in final):.3e}',
                            f'{mean(r["negative_inflow"]["fraction"] for r in final):.3%}',
                            f'{mean(g["fraction"] for g in gaps):.3%}', missing/count if count else None])
    table("切分|组|投影前残差|投影后残差|负值比例|低于观测比例|平均缺口", records)


def mechanisms(lines, table, results, geometry):
    def probe(split, a, op, output=0):
        return mean(results[f][a][MAIN+"/"+split]["probe"][op]["delta"][output][0] for f in FREQ)

    lines.extend(["### 非线性是否影响预测", "",
        "带截距线性拟合只看本模型表值。A/C 是数值对照。下表对四频等权，原生与替换使用同一批固定窗。"
        "解释率高仍可能伴随预测变化。替换只反映已有权重对这部分表值的依赖，不能等同于从头训练线性模型。", ""])
    table("组|线性解释率|验证投影前 Δ|验证投影后 Δ|测试投影前 Δ|测试投影后 Δ|验证去交互 Δ", [
        [a, f'{mean(geometry[f][a][MAIN]["linear"]["explained"] for f in FREQ):.4%}',
         *[probe(sp, a, "linear", i) for sp in SPLITS for i in (1, 0)], probe("validation", a, "drop_I")]
        for a in ARMS])
    lines.extend([
        "主角色验证探针中，D 只打乱 S、只打乱生成器输入、只打乱直接 NID 时，投影后流入 MAE 依次变化 "
        f"{probe('validation', 'D', 'shuffle_s'):+.6f}、{probe('validation', 'D', 'generator_nid'):+.6f}、"
        f"{probe('validation', 'D', 'base_nid'):+.6f}。"
        f"去掉道路与位置交互后，E 和 D 分别变化 {probe('validation', 'E', 'drop_I'):+.6f} 与 "
        f"{probe('validation', 'D', 'drop_I'):+.6f}。模型同时使用道路均值与位置变化。"
        "这些干预改变了输入分布，影响大小不能直接解释模型间的全量误差差距。", ""])
    table("组|道路项范数|交互项范数|道路均值跨路标准差¹|每路交互能量（零 / 低 / 中 / 高）", [
        [a, *[mean(g["norm"][part] for g in geo) for part in ("R", "I")], mean(g["road_rms"] for g in geo),
         " / ".join(f'{mean(g["strata"]["level/"+level]["I"] for g in geo):.4f}'
                    for level in ("zero", "low", "mid", "high"))]
        for a in GROUPS for geo in [[geometry[f][a][MAIN] for f in FREQ]]])
    lines.extend(["¹ 各通道分别算跨路总体标准差，再平均通道。范数按广播后的整表计算，交互能量为平方和除以组内道路数。"
                  "表中各列均取主角色四频平均。", ""])


def training_notes(study, lines, table, results):
    strata = {}
    for a in ARMS:
        for f in FREQ:
            for row in rows(study.part("score", a, f)/"gradients.csv"):
                if row["axis"] == "level":
                    strata.setdefault((a, row["label"], int(row["epoch"])), []).append(row)

    def ratio(a, level, ep):
        values = strata[a, level, ep]
        check(len(values) == len(FREQ), (a, level, ep))
        if any(int(r["zero"]) == int(r["roads"]) for r in values):
            return "NA"
        return f'{mean(float(r["negative"]) for r in values):.1%}'

    lines.extend(["### 道路间的梯度差异", "",
        "各流量组列出第 1、60、100 轮首批中两路梯度余弦为负的比例，按频率等权。"
        "全局余弦会受高范数道路影响，不能由其正负判断每一条路。", ""])
    table("组|零均流|低流|中流|高流|末轮全局余弦|末轮减最佳验证 MAE", [
        [a, *[" / ".join(ratio(a, level, ep) for ep in (1, 60, 100)) for level in ("zero","low","mid","high")],
         mean(r["gradients"][-1]["cosine"] for r in training), mean(r["gap"] for r in training)]
        for a in ARMS for training in [[results[f][a]["training"] for f in FREQ]]])
    gap, f, a = max((results[f][a]["training"]["gap"], f, a) for f in FREQ for a in ARMS)
    hw = sorted({study.state["jobs"][f+"/"+a+"/train"]["summary"]["hardware"] for f in FREQ for a in ARMS})
    lines.extend([f"末轮验证回退最大的是 {f} 的 {a}，比第 {results[f][a]['roles'][MAIN]['epoch']+1} 轮高 {gap:.6f}。"
        "100 轮每轮 347 次更新均通过有限梯度检查，无跳步。末轮回退提示后期泛化风险，"
        "仅靠六次首批快照无法把回退归因于两路冲突。"
        f"新训练使用 {'、'.join(hw)}，训练和评价批量为 16 和 32，关闭 AMP 和 TF32。"
        "历史 E 沿用原记录。实时生成仍要构造完整位置表，参数节省不能直接折算为吞吐或显存节省。", ""])
