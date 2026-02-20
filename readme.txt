# Data Preprocess
uv run python data/preprocess.py   --mode npz   --images-root data/protstate_images   --masks-root data/prostate_masks   --out-dir data/prostate_npz   --mask-axis yxz   --slice-axis 0   --transpose-mask   --skip-empty

# Visualize NPZ file (Validate data preprocessing)
uv run python data/visualize_npz.py   --npz-dir data/prostate_npz/prostate_npz_train   --out-dir data/prostate_npz_vis   --num 8   --seed 42

# Run Model Inference
uv run python medsamtest.py   --dcm-path images/Prostate3T-01-0002   --pick-box   --out gt_data/pred_0002.nrrd  --viz-out gt_data/pred_0002.png --key-slice-idx 16

# Validation Set (Not used for training)
3T-01-0002
3T-01-0008
3T-01-0009
3T-01-0010
3T-01-0016
3T-01-0017
3T-01-0019
Dx-01-0038
Dx-01-0044
Dx-01-0056
Dx-01-0060
Dx-01-0075
(12/59, ~20%)