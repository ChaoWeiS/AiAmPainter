"""Show recent Qualcomm AI Hub jobs with their status messages, and remember
successful SDXS compiles in sdxs_512/jobs.json so sdxs_export.py can reuse them."""
import json, os
import qai_hub as hub

# Newer clients list jobs via get_job_summaries; always include the failed painter compile.
ids = ["j56xoje05"]
try:
    ids += [js.job_id for js in hub.get_job_summaries(limit=15)]
except Exception as e:
    print("(could not list recent jobs:", e, ")")
seen, jobs = set(), []
for i in ids:
    if i in seen: continue
    seen.add(i)
    try:
        jobs.append(hub.get_job(i))
    except Exception as e:
        print(i, "->", e)
saved = {}
try:
    saved = json.load(open("sdxs_512/jobs.json"))
except Exception:
    pass
lines = []
for j in jobs:
    st = j.get_status()
    line = f"{j.job_id}  {type(j).__name__:<14} {j.name:<40} {st.code:<10} {st.message or ''}"
    print(line); lines.append(line)
    for part in ("text_encoder", "painter"):
        if j.name == f"aiampainter-sdxs-{part}" and st.success and part not in saved \
                and type(j).__name__ == "CompileJob":
            saved[part] = j.job_id
os.makedirs("sdxs_512", exist_ok=True)
json.dump(saved, open("sdxs_512/jobs.json", "w"), indent=2)
open("sdxs_512/aihub_jobs.txt", "w", encoding="utf-8").write("\n".join(lines))
print("\nSaved:", saved)
