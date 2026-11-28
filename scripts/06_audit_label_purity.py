"""Phase 4c: label-purity audit of the keyword consolidation -> paper Table 1."""
import pandas as pd

from common import CFG, Checks, df_to_md, p, write_report

ROV = ("rov_",)
FAUNA_VEG = ("animal_", "plant", "branch_wood")
UNKNOWN = ("unknown",)


def material(name: str) -> str:
    return name.rsplit("_", 1)[-1] if "_" in name else name


def purity(name: str, group: str) -> tuple[str, str]:
    """(verdict, subtype) for one source category inside its group."""
    n = name.lower()
    if group in ("plastic", "metal"):
        return ("true-material", "") if material(n) == group else ("mismatched", f"{material(n)} in {group}")
    if group == "foam":
        return ("true-material", "") if "foam" in n else ("mismatched", "living sponge in foam")
    # other
    if n.startswith(ROV):
        return ("non-litter", "ROV parts")
    if n.startswith(FAUNA_VEG):
        return ("non-litter", "fauna/vegetation")
    if n.startswith(UNKNOWN):
        return ("unknown", "unknown")
    return ("mismatched", "litter in other")


def main():
    cg = pd.read_csv(p("reports") / "category_groups.csv")
    cg[["verdict", "subtype"]] = [purity(n, g) for n, g in zip(cg.name, cg.group)]
    cg.to_csv(p("reports") / "label_purity.csv", index=False)

    tot = cg.groupby("group").instances.sum()
    plastic_bad = cg[(cg.group == "plastic") & (cg.verdict == "mismatched")]
    other_litter = cg[(cg.group == "other") & (cg.subtype == "litter in other")]
    other_break = cg[cg.group == "other"].groupby("subtype").instances.sum()

    rows = []
    for g in CFG["groups"]:
        sub = cg[cg.group == g].sort_values("instances", ascending=False)
        mism = sub[sub.verdict == "mismatched"].instances.sum()
        ref = CFG["paper_table1"][g]
        rows.append({"group": g, "source_cats": len(sub), "instances": int(sub.instances.sum()),
                     "share_%": round(100 * sub.instances.sum() / cg.instances.sum(), 1),
                     "mismatched": int(mism), "mismatched_%": round(100 * mism / sub.instances.sum(), 1),
                     "paper_cats": ref["cats"], "paper_instances": ref["instances"],
                     "members": ", ".join(f"{n} ({i})" for n, i in zip(sub.name, sub.instances))})
    t1 = pd.DataFrame(rows)
    t1.loc[len(t1)] = {"group": "Total", "source_cats": t1.source_cats.sum(), "instances": t1.instances.sum(),
                       "share_%": 100.0, "mismatched": t1.mismatched.sum(), "mismatched_%": "",
                       "paper_cats": 40, "paper_instances": 31555, "members": ""}
    t1.drop(columns="members").iloc[:-1].to_csv(p("reports") / "table1_label_space.csv", index=False)

    write_report("table1_label_space.md",
                 "# Table 1 - consolidated label space and purity\n\n" + df_to_md(t1) + "\n")
    write_report("label_purity.md",
                 "# Label-purity audit\n\n"
                 f"- **plastic**: {plastic_bad.instances.sum():,} / {tot['plastic']:,} "
                 f"({100 * plastic_bad.instances.sum() / tot['plastic']:.1f}%) is not plastic: "
                 + ", ".join(f"{n} {i:,}" for n, i in zip(plastic_bad.name, plastic_bad.instances)) +
                 " (paper: 4,501 / 8,458 = 53.2%).\n"
                 f"- **foam**: {', '.join(cg[cg.group == 'foam'].name)} only ({tot['foam']:,}); "
                 "no foam litter exists in SeaClear, the group is living sponge.\n"
                 f"- **metal**: all {tot['metal']:,} instances are metal.\n"
                 f"- **other**: {other_litter.instances.sum():,} / {tot['other']:,} "
                 f"({100 * other_litter.instances.sum() / tot['other']:.1f}%) is litter: "
                 + ", ".join(f"{n} {i:,}" for n, i in
                             zip(*other_litter.sort_values('instances', ascending=False)[['name', 'instances']].T.values))
                 + " (paper: 5,115 / 20,383 = 25.1%).\n"
                 "- **other breakdown**: " + ", ".join(f"{k} {v:,}" for k, v in other_break.sort_values(ascending=False).items())
                 + " (paper: fauna/vegetation 13,110, litter 5,115, unknown 1,195, ROV parts 963).\n\n"
                 "## Per-category verdicts\n\n" + df_to_md(cg) + "\n")
    c = Checks("Phase 4c label purity")
    c.add("plastic mismatched == 4501", plastic_bad.instances.sum() == 4501, str(plastic_bad.instances.sum()))
    c.add("foam == animal_sponge 1110", list(cg[cg.group == "foam"].name) == ["animal_sponge"] and tot["foam"] == 1110)
    c.add("other litter == 5115", other_litter.instances.sum() == 5115, str(other_litter.instances.sum()))
    c.add("other fauna/veg == 13110", other_break.get("fauna/vegetation", 0) == 13110,
          str(other_break.get("fauna/vegetation", 0)))
    c.add("other unknown == 1195", other_break.get("unknown", 0) == 1195)
    c.add("other ROV == 963", other_break.get("ROV parts", 0) == 963, str(other_break.get("ROV parts", 0)))
    c.summary()


if __name__ == "__main__":
    main()
