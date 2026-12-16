# Introductory fuzzy-rule illustrations

- `figures/` contains the 11 manuscript PNG files, byte-for-byte copies from the
  historical `FuzzyModels` folder. `FSets2.png` is named `Fsets2.png` here to match
  LaTeX.
- `source/QuantifiersBasedModels.ipynb` preserves the stored notebook outputs.
  The startup cell uses local imports alongside the copied helper modules.
  Open the notebook from `source/`. Its later examples also use
  `funcnihodnoty.xlsx`. NumPy 1.26 can load the historical helper module.
  The original PNG metadata identifies Matplotlib 3.5.2.

Counting cells from 1, cell 3 defines the fuzzy sets and computes the Mamdani and
implicative models. Its stored outputs match five manuscript panels exactly,
and its Łukasiewicz Mamdani panel is nearly pixel-identical.
Cell 5 contains the weighted cases. Two stored panels match `W2rulesL.png` and
`W2rulesP.png` exactly. Before rerunning the weight comparisons in cell 5,
recompute `Wmodel2ILuk` and `Wmodel2IProd` after each change of weights.
The stored outputs do not establish an exact match for `Fsets2.png`,
`W2mamdL.png`, or `W2mamdP.png`. For the manuscript use the archived PNGs.
