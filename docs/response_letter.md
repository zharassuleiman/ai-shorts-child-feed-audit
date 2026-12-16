# Response to peer review (Task 4 → final paper)

| Reviewer comment (Task 4 feedback) | Change in the final paper |
|---|---|
| Page 4 was half empty | Layout checked on the final PDF: all 4 pages are filled; figures resized to fill the column |
| No `.bib` file | `paper/references.bib` is used through BibTeX (`\bibliography{references}`); citations use `~\cite{}` |
| Too little hedging | Abstract, Discussion and Conclusion use "suggests", "is consistent with", "may"; no causal claims; limitations stated |
| Hyphen used for ranges | Ranges use the en-dash (`--` in LaTeX), e.g. 0.30--0.45 |
| Data were synthetic | Final results use real, recorded and hash-verified sessions; the pipeline refuses synthetic data (`--require-real`) |
| Reproducibility | `bash run_all.sh` reproduces every table and figure; `make_paper_numbers.py` writes the numbers into the paper |

*(Add any additional reviewer comments from the peer-review round as new rows before submitting.)*
