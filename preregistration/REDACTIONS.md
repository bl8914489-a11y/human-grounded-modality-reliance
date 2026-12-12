# Redactions in the public copy of the preregistration material

The criterion files and the M3 material in this folder were hashed (SHA-256) when they were written; the original hashes are kept unchanged in `MANIFEST_sha256_original_criteria.txt` and `MANIFEST_sha256_original_m3.txt`.

For the public release, a small number of internal remarks that are unrelated to the decision criteria were removed: notes on target venues, budget and machine costs, work instructions, and remarks on who asked for an analysis. Each removal is marked in place with `〔内部备注已删去〕` ("internal remark removed"). **No decision criterion, threshold, test, model definition, interpretation rule, date or result was changed.** Because of these edits, the files listed below no longer match their original hashes; their new hashes are in `MANIFEST_sha256_public.txt`. All other files are byte-identical to the originals. The unredacted originals are available from the authors on request.

| File | What was removed |
|---|---|
| criteria/1_registrations/stage1_project_plan_README_准备清单.md | target-venue note (line 3); §1.4 run-count and budget estimate; §3 machine and cost configuration; §4 step-by-step work instructions; §7 to-do list; short workflow remarks in the headings of §4.5, §4.6 and §5, item 4 and the end of item 5 of §6, and the cost of a one-fold run in §4.6. The criteria in §1.1–1.3, §4.6 (D0) and §5 (D0–D2) are unchanged. |
| criteria/1_registrations/stage1_analysis_script_07_analyze.py | two workflow remarks in the docstring (lines 8–9). Code, including the `PREREG` thresholds, unchanged. |
| criteria/1_registrations/stage2_预注册_RAVDESS跨库对齐_20261201.md | two phrases about anticipated review (lines 7 and 21). |
| criteria/1_registrations/stage6_R3_常数门控A8_20261205.md | one phrase about an internal checklist (line 19). |
| criteria/1_registrations/stage7_R4_两阶段拼接与测试时固定门控_20261206.md | the source of the request in the title (line 1). |
| criteria/README_OSF.md | the description of `2_superseded_plan/` (now marked as withheld); "OSF deposit" changed to "public deposit" in the timing note, since the material is now deposited with the code. |
| criteria/2_superseded_plan/论文一_执行规划书_最小可投版.docx | withheld entirely: the earlier execution plan for the project's original topic (schedule, budget, venue planning). Its decision points were replaced by the stage-1 criteria before any experiment was run, and it governs no reported result. |
| m3_reproduction/预先设定_M3_复现视频协议_20261210.md | the source of the request in the title (line 1); budget note (line 19). |
| m3_reproduction/m3_run.py | the source of the request in the first comment line. |
