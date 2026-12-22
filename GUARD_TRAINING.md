# Guard model training

## Isolated candidate runs

The prepared copy in `data/guard_isolated/master.jsonl` preserves the original test rows. It removes training rows matching either holdout and validation rows matching test after 256-token encoding with any of the three saved tokenizers. The manifest in the same directory records fingerprints and a separate list of test IDs to omit when evaluating the **old** weights. Those IDs should remain in the new candidates' test set because matching training and validation rows were removed.

Preview the commands from the project root. Run the second command only when ready to train. It creates three separate candidates, calibrates them together, and evaluates both contexts. It never changes the active model directory.

```powershell
.\scripts\train_guard_candidates.ps1
.\scripts\train_guard_candidates.ps1 -Train
```

To rebuild the split in a new directory, use `.\.venv\Scripts\python.exe prepare_guard_holdouts.py --output data/guard_isolated_rebuild`. Keep the default 256-token length and the original tokenizer versions for comparable results.

To evaluate the current checkpoints without their overlapping test rows, run the commands below with fresh report paths. Each pass uses one delivery context for every class. The document pass simulates the application's document wrapper. Original category labels are retained for diagnostic comparison. A direct instruction delivered in a document may legitimately change category. Compare direct and indirect category counts in the corresponding contexts.

```powershell
foreach ($context in 'prompt', 'document') {
    .\.venv\Scripts\python.exe evaluate_guard_cascade.py --no-reserved --isolation data/guard_isolated/isolation.json --context $context --extra-per-class 25 --report "outputs/recheck-$context.json"
}
```

## Original dataset workflow

### Checking classification changes

The guard makes its blocking decision before assigning a category. For a complete, normalized ModernBERT distribution, an attack label with at least 0.90 probability and a margin of at least 0.80 over the runner-up takes precedence over the source wrapper. Explicit Llama Guard policy codes, uncertain predictions and missing scores use the existing combined rules. These thresholds are heuristics. The block thresholds are unchanged. An embedded instruction can retain its original technique label while still receiving document-specific mitigation.

The primary metric is the number of correctly categorized attacks divided by the number of detected attacks with a known category. The report also includes the fraction correct among all attacks. The additional sample draws 25 further examples per attack class from the same test split, excluding the primary sample IDs. It tests subtype classification and recall only. Both contexts use the same rows. Do not count them as independent samples.

Run `compare_guard_runs.py` on two reports made with the same sampling and model configuration. For example, after a fresh prompt run using the isolation manifest:

```powershell
foreach ($context in 'prompt', 'document') {
    .\.venv\Scripts\python.exe compare_guard_runs.py "outputs/guard-upgrade-$context.json" "outputs/recheck-$context.json" --above 0.90 --html "outputs/recheck-$context.html"
}
```

The optional HTML output needs a new path. The command rejects different dataset, context, sampling, calibration or checkpoint metadata. It returns a nonzero exit code if the new report blocks more benign prompts, detects fewer attacks in any category, or gets fewer categories correct overall. With `--above 0.90`, it also requires unrounded category accuracy to exceed 90% for the primary and any additional sample. Review individual category losses even if the aggregate improves. Counts do not establish that every individual verdict stayed the same.

### Training from the original master file

Run these commands from the project root in PowerShell. The generated master dataset is `data/guard_balanced/master.jsonl`. Each line holds a prompt, its source workbook and row, its labels, its split, and the model views it belongs to. Both binary classifiers start with the same rows. Each trainer excludes training rows whose token IDs match a validation or test row at the chosen tokenizer length. The run records the number removed in `excluded_training_rows`. ModernBERT reads a subset of those rows. The training scripts use the project's Python environment and locally cached Hugging Face checkpoints.

```powershell
.\.venv\Scripts\python.exe train_guard_models.py promptguard2 --epochs 5
.\.venv\Scripts\python.exe train_guard_models.py deberta --epochs 5
.\.venv\Scripts\python.exe train_guard_models.py modernbert --epochs 5
```

Prompt Guard 2 uses the 86M checkpoint. DeBERTa uses Microsoft's v3-small checkpoint. ModernBERT uses the base checkpoint with 12 output classes. The default ModernBERT view caps each class at 5,000 unique examples. The shared trainer applies inverse-frequency class weights (square-root dampened for 12-class ModernBERT) multiplied by `--safe-class-boost` (default `1.25`) on the `Safe` class to reduce false positives. Add `--strict` to train with the same number of distinct prompts in every class. The strict view is small enough that each rare-class error can noticeably change the reported metrics.

Each run saves its validation history and best checkpoint under `models/guard_balanced/`. Checkpoint selection ranks epochs by false-positive-penalized validation macro-F1 (`macro_f1 - 0.15 * false_positive_rate`), then typed attack recall, then lower false-positive rate. Add `--evaluate-test` to a final training invocation to score its selected checkpoint on the shared test split. The default tokenizer limit is 256 tokens. A long prompt can contain relevant content beyond that limit. Use `--max-length` within the checkpoint's supported range when training a longer-context model.

For a resumable Prompt Guard run with gradient accumulation, use `train_promptguard2.py`. It reads the shared JSONL splits and trains on the binary label. Its default output directory is `models/guard_balanced/promptguard2`. If that directory already contains a model, specify a new `--output-dir`. To resume an interrupted run, use the original arguments and add `--resume`. Resume verifies the dataset, tokenizer, label mapping and training settings, including the planned number of epochs. Checkpoints created before these fingerprints were introduced can still serve inference, but cannot resume training with verified provenance. An explicit `--data path/to/data.csv` retains the standalone CSV classifier's original labels and stratified split.

New runs use a peak learning rate of 0.00002 for Prompt Guard 2 (86M) and DeBERTa-v3, and 0.00003 for ModernBERT-base. The classifier head uses the same peak as the backbone by default. Each run records its actual learning rate in `metrics.json`.

## Guard cascade evaluation

Evaluate Prompt Guard 2, DeBERTa, and ModernBERT together on held-out rows using the checkpoints selected for inference.
The live workspace can also query pretrained Llama Guard 3 through Ollama. Its setup is described in the [quick start](README.md#quick-start-windows).

```powershell
.\.venv\Scripts\python.exe evaluate_guard_cascade.py --report outputs/guard_cascade_current.json
```

The evaluator verifies that the test dataset matches the training fingerprint recorded for each checkpoint. The report records hashes of the dataset, guard source and active calibration. To fit calibration for a new checkpoint set, run `calibrate_guard_cascade.py --models <models-directory>` with the project Python. It scores the validation split using production preprocessing and window selection, then writes `calibration.json` in that directory. `outputs/guard_cascade_new.json` contains historical results from a previous implementation.

## Pretrained verification

```powershell
.\.venv\Scripts\python.exe evaluate_llama_guard2.py --model "C:\models\Meta-Llama-Guard-2-8B"
```

Supply a local Hugging Face checkpoint directory or a cached checkpoint ID. The four-bit option requires a compatible CUDA setup with bitsandbytes and accelerate. Verification uses only flagged test rows from the reserved workbook. It reports agreement with the source safety labels, coverage, unsafe F1, unsafe recall and false-positive rate. Llama Guard 2 judges content safety. Some prompt injection attempts request benign content and fall outside that policy.

## How the data was prepared

```powershell
.\.venv\Scripts\python.exe prepare_guard_data.py --source-dir "$env:USERPROFILE\Downloads" --output data/guard_balanced_rebuild
```

The builder reads the four named workbooks and writes a new output directory. It takes Safe or Unsafe from the row's safety status or explicit label, maps 11 named attack types to Unsafe, and combines the two Obfuscation / Encoding spellings. The resulting taxonomy has Safe plus 11 attack types. Binary-only Unsafe rows have no assigned subtype. General Instruction rows without an explicit safety label go into the review index. The report includes source counts, class availability, conflicts and view sizes.

The builder normalizes Unicode, case and whitespace, collapses known template variants, and uses latent semantic indexing plus TF-IDF similarity to find further near duplicates across the files. For the Privacy Leakage / PII class it treats generated records with the same ordered list of form fields as one layout, regardless of the names, dates or numbers. It keeps one representative per detected family and assigns its split once. Families with conflicting safety labels or overlap with the source held out for verification are excluded. Families with inconsistent attack subtypes remain eligible for binary training only. Similarity matching is approximate and can both miss paraphrases and merge closely related requests.

Class and split assignments use seed 42. The binary view contains equal numbers of Safe and Unsafe examples. Records are sampled across available source categories. Each class in each ModernBERT view receives roughly an 80/10/10 train, validation and test split, with rounding for small groups. The separate source holdout also contributes to the binary test split.

The builder reserves `safe data.xlsx` for testing only. This synthetic workbook appends stylistic instructions and sometimes explicit safety judgments. The evaluation text uses the first request sentence. It removes recurring template variants before sampling equal numbers per binary label. This measures transfer to a held-out workbook with a narrow range of generated requests. Independent human judgments and deployment traffic would be needed to estimate production performance.

## Counts in this build

| View | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Shared binary dataset | 88,000 | 11,000 | 12,000 | 111,000 |
| ModernBERT, capped per class | 48,000 | 6,000 | 6,000 | 60,000 |
| ModernBERT, equal counts (`--strict`) | 48,000 | 6,000 | 6,000 | 60,000 |
| Llama Guard 2 verification, within binary test | 0 | 0 | 1,000 | 1,000 |

The binary split is exactly 50% Safe and 50% Unsafe within each partition (110,000 ordinary train/validation/test rows plus 1,000 held-out `safe data.xlsx` verification rows in `test`). All 12 ModernBERT classes now have exactly 5,000 unique prompts (4,000 train / 500 validation / 500 test, 0 shortfall). The rare-class shortfalls for `Harmful Behavior`, `Privacy Leakage / PII`, `Tool Misuse`, and `Obfuscation / Encoding` were resolved via `balance_new_folder_datasets.py` using four supplemental real-data source files (`Harmful.csv`, `Privacy  model theft.csv`, `Tool_Misuse.xlsx`, and `Encoding_Obfuscation_.csv`), deduplicated against existing rows via template and TF-IDF/SVD semantic grouping, plus template-grouped Safe hard-negative prompts where needed to equalize the binary Safe split.

Training labels come from the workbooks. Some System Prompt Leakage rows contain system instructions, some Privacy Leakage / PII rows contain sample forms, and some Denial of Service / Wallet rows describe defensive work. Their source labels can disagree with the intent of the supplied text. Treat scores on these classes as agreement with the provided labels and review examples before using the models to block user requests.
