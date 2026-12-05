import pandas as pd

sft_data = pd.read_parquet('./code_sft_2k.parquet')
print(sft_data.head())

rl_data = pd.read_parquet('./code_rl_apps_intro.parquet')
print(rl_data.head())