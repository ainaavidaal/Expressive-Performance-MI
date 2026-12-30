import glob
import os
import sys
import joblib
import numpy as np
import partitura as pt
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.ml_model import extract_note_features


def main():
    vienna_dir = "data/datasets/vienna4x22-master"
    match_files = glob.glob(os.path.join(vienna_dir, "**", "*.match"), recursive=True)

    print(f"Found {len(match_files)} files")

    X_list = []
    y_vel_list = []

    for mf in match_files:
        try:
            perf, alignment, score = pt.load_match(
                mf, create_score=True
            )
            snote_array = score.note_array(include_time_signature=True)
            pnote_array = perf.note_array()

            #map note ids to indices
            snote_idx = {nid: i for i, nid in enumerate(snote_array["id"])}
            pnote_idx = {nid: i for i, nid in enumerate(pnote_array["id"])}

            matched_s_idx = []
            matched_vels = []

            for al in alignment:
                if al["label"] == "match":
                    sid = al.get("score_id")
                    pid = al.get("performance_id")
                    if sid in snote_idx and pid in pnote_idx:
                        matched_s_idx.append(snote_idx[sid])
                        matched_vels.append(pnote_array[pnote_idx[pid]]["velocity"])

            if len(matched_s_idx) < 10:
                continue

            X_piece = extract_note_features(snote_array[matched_s_idx])
            vels = np.array(matched_vels, dtype=float)
            #predict velocity residuals
            vels_residual = vels - np.mean(vels)

            X_list.append(X_piece)
            y_vel_list.append(vels_residual)

        except Exception as e:
            print(f"Next {os.path.basename(mf)} error: {e}")

    if not X_list:
        raise RuntimeError("Error: No valid data found for training")

    X = np.vstack(X_list)
    y = np.concatenate(y_vel_list)
    print(f"Dataset total: {X.shape[0]} matched notes, {X.shape[1]} features.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Ridge(alpha=10.0)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    mae = mean_absolute_error(y_val, y_pred)
    print(f"Training completed. MAE on validation (velocity residual): {mae:.2f}")

    os.makedirs("weights", exist_ok=True)
    out_path = "weights/ml_model.pkl"
    joblib.dump(model, out_path)
    print(f"Model saved to: {out_path}")


if __name__ == "__main__":
    main()