# HYBIM AI — Removed Files Report

## Verification Process
Before removing any file, all `.py`, `.html`, `.js`, and `.css` files in `d:\team59` were searched to verify zero static or dynamic references. After removal, 89+ automated unit, security, analytics, and Playwright regression tests were executed and passed.

## Removed Unused Temporary, Debug & Backup Files (40 Files)
### Backup Files (4)
- `app.py.phase1_backup`
- `guard_pipeline.py.phase1_backup`
- `templates/index.html.phase1_backup`
- `static/js/app.js.phase1_backup`

### Unused Legacy Preview & Script Files (2)
- `hybim_redesign_preview.html`
- `static/js/login-scene.js`

### Temporary Ad-Hoc Patch & Debug Scripts (26)
- `find_exact_text.py`, `find_exact2.py`
- `find_full_block.py`, `find_full_block2.py`, `find_full_block3.py`, `find_full_block4.py`, `find_full_block5.py`, `find_full_block6.py`, `find_full_block7.py`
- `find_text.py`, `find_text2.py`, `find_text3.py`, `find_text4.py`, `find_text5.py`, `find_text6.py`, `find_text7.py`
- `fix_app.py`, `fix_app2.py`
- `fix_final.py`, `fix_final2.py`, `fix_final3.py`, `fix_final4.py`, `fix_final5.py`, `fix_final6.py`
- `fix_uncertain.py`, `fix_uncertain_final.py`

### Temporary Text Dumps (8)
- `block_output.txt`, `block_output2.txt`
- `full_block.txt`, `full_block2.txt`, `full_block3.txt`, `full_block4.txt`, `full_block5.txt`, `full_block6.txt`

## Retained Uncertain Files (Reported for User Review)
The following files appear unreferenced at runtime but were **retained** to avoid removing potential user artwork, logs, or offline training/reporting scripts:
- `templates/Futuristic Neon Brain Knot Emblem.png` (1.23 MB source artwork asset)
- `train_80_10_10.log`, `train_80_10_10_run2.log` (historical training logs)
- `templates/guard_classifier_report.html`, `templates/guard_comparison.html`, `templates/guard_visual_report.html` (offline report generation templates)
- `models/guard_balanced_backups/*`, `data/guard_balanced_prev_synthetic/*`, `data/guard_balanced/backup_before_balance/*` (protected model/dataset backups)
