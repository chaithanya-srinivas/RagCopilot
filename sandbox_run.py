import builtins, sys, io
import pandas as pd

# Load a demo table (we'll generalize later)
df = pd.read_csv("data/sales.csv")

# --- super-minimal sandbox ---
# allow only a tiny subset of harmless builtins
ALLOWED_BUILTINS = {"len": builtins.len, "range": builtins.range, "min": builtins.min, "max": builtins.max, "sum": builtins.sum, "abs": builtins.abs, "print": builtins.print}
SAFE_GLOBALS = {"__builtins__": ALLOWED_BUILTINS, "pd": pd, "df": df}

# example user code (later this will come from the LLM, with your approval)
USER_CODE = """
# Group rows by region and count
result = df.groupby('region').size().reset_index(name='rows')
print(result.to_string(index=False))
"""

# capture stdout
buf = io.StringIO()
old_stdout = sys.stdout
sys.stdout = buf
try:
    exec(USER_CODE, SAFE_GLOBALS, {})
finally:
    sys.stdout = old_stdout

out = buf.getvalue().strip()
print("=== SANDBOX OUTPUT ===")
print(out if out else "(no output)")
