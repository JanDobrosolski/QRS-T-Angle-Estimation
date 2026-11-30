# Split manifests and seeds

| File | Content |
|---|---|
| `ptbxl_splits.csv` | PTB-XL v1.0.3: `ecg_id`, `patient_id`, `strat_fold`, `split` (train/val/test), `filename_hr` (500 Hz record path). Folds 1-8 train, 9 validation, 10 test. |
| `ludb_splits.csv` | LUDB v1.0.1: `record_id`, `patient_id` (one record per patient), `split`. 140 train / 30 validation / 30 test. |
| `split_stats.json` | Records and patients per subset. |
| `seeds.json` | Seeds: LUDB split and U-Net 0, CNN-BiLSTM 0-2. |

No patient appears in more than one subset. The lists contain identifiers only; the signals come from PhysioNet.
Windows with no QRS-T pair or more than M = 9 pairs are removed after the split (see the paper, Table of split statistics).
