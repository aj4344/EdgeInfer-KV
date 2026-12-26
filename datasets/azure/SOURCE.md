# Azure LLM inference traces, 2023

The experiments replay two production traces published by Microsoft Azure. The CSV files are
not committed; `experiments/download_azure_traces.py` fetches them into this directory and
rejects any file whose checksum differs from the one listed here.

| Field | Value |
|---|---|
| Publisher | Microsoft Azure, repository `Azure/AzurePublicDataset` |
| Dataset page | <https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md> |
| License | Creative Commons Attribution 4.0 International (CC-BY-4.0) |
| Associated paper | Patel et al., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting", ISCA 2024 |

## Files

| File | Requests | SHA-256 |
|---|---|---|
| `AzureLLMInferenceTrace_code.csv` | 8,819 | `54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6` |
| `AzureLLMInferenceTrace_conv.csv` | 19,366 | `2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8` |

Both are served from
`https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/`.

## Schema

| Column | Type | Meaning |
|---|---|---|
| `TIMESTAMP` | `YYYY-MM-DD HH:MM:SS.fffffff` | Invocation time |
| `ContextTokens` | integer | Number of prompt tokens |
| `GeneratedTokens` | integer | Number of generated tokens |

Rows are ordered by time and each file covers roughly one hour. The dataset page gives the
collection date as 11 November 2023, whereas the timestamps in the files read 16 November
2023. Only differences between timestamps are used here, so the discrepancy has no effect.

## What the traces do not contain

Prompt text is withheld for privacy, so neither prompt content nor shared prefixes can be
recovered. Experiment 3 therefore adds a synthetic system prompt to each request and says so.
The traces also do not identify the model or hardware that served the requests.
