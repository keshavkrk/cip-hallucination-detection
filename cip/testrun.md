# How to Run CIP Evaluation (WSL)

```bash
cd /mnt/c/Users/krkes/OneDrive/Documents/Projects/cip
export GROQ_API_KEY=""
python cip/src/test/evaluate_500.py
```

## Resume after interruption
Just re-run the same command. The script auto-resumes from
`cip/src/test/eval_checkpoints/progress.json`.

## Reset (start fresh)
```bash
rm -rf cip/src/test/eval_checkpoints
python cip/src/test/evaluate_500.py
```