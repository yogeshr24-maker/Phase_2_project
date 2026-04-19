Quick run instructions (Windows PowerShell)

1. Activate the project virtual environment:

   ```powershell
   & ".\.venv\Scripts\Activate.ps1"
   ```

2. Install requirements (optional if already installed):

   ```powershell
   & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
   ```

3. Smoke test dataset generation:

   ```powershell
   & ".\.venv\Scripts\python.exe" run_example.py
   ```

4. Run preprocessing examples (creates scaled CSVs and `scaler.pkl`):

   ```powershell
   & ".\.venv\Scripts\python.exe" preprocessing_example.py
   ```

5. Train and evaluate models on `radar_dataset_2000_each.csv`:

   ```powershell
   & ".\.venv\Scripts\python.exe" train_models.py
   ```

Notes:
- The repo expects `radar_dataset_2000_each.csv` in the project root. Use `generate_dataset_csv` in `radar_dataset.py` to create it if needed.
- All commands assume Windows PowerShell; adjust paths for other shells.
