# Brain Encoding of Naturalistic Stories

[![tests](https://github.com/badalgupta-ai/narratives-encoding/actions/workflows/tests.yml/badge.svg)](https://github.com/badalgupta-ai/narratives-encoding/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

Predicting fMRI responses to spoken stories from language model and speech model features, using the open [Narratives](https://openneuro.org/datasets/ds002345) dataset (Nastase et al., 2021).

People in the scanner just listened to stories. The question is how much of their brain activity can be predicted from *what they were hearing*, which parts of the brain track which kind of information, and how close the model gets to the best it could possibly do.

## What this does

1. **Aligns words to brain time.** Word timestamps (Gentle forced alignment) are moved onto the 1.5 s fMRI grid with a Lanczos filter, which avoids aliasing when going from ~3 words/s to one sample every 1.5 s.
2. **Extracts stimulus features**
   - Baseline: word rate and the audio amplitude envelope
   - Semantic: every hidden layer of GPT-2, one causal vector per word (sliding 512-token context, last sub-word token per word)
   - Acoustic: a middle layer of wav2vec 2.0, averaged within each TR
3. **Fits ridge encoding models** for all 400 Schaefer parcels, with FIR delays (1.5 to 7.5 s) so the model learns the hemodynamic response itself. Regularization is picked per parcel with nested leave-one-story-out cross-validation.
4. **Tests on stories the model never saw**, and separately on **a subject the model never saw** listening to **a story it never saw**.
5. **Analyses**
   - **Layer sweep:** which GPT-2 layer best predicts each brain network, plus a map of each parcel's preferred layer
   - **Modality comparison and variance partitioning:** how much variance is unique to semantic features, unique to acoustic features, or shared
   - **Noise ceiling:** how close predictions come to the limit set by how consistent people's brains are with each other
   - **Statistics:** circular-shift permutation tests (keep autocorrelation, break alignment) with Benjamini-Hochberg FDR correction

## Quick start

```bash
git clone https://github.com/badalgupta-ai/narratives-encoding
cd narratives-encoding
pip install -e ".[all]"

pytest                 # 14 tests, a few seconds
narrenc demo           # full pipeline on synthetic data, no downloads
```

### Real data

```bash
python scripts/download_narratives.py --max-subjects 15   # ~6 GB, plain HTTPS, no account

narrenc features -c configs/default.yaml -v         # GPT-2 + wav2vec features (~10 min on CPU)
narrenc check-alignment -c configs/default.yaml     # confirm story onset timing
narrenc fit -c configs/default.yaml -v              # all analyses + figures (~40 min on 2 CPUs)
```

The preprocessed scans and Gentle word timings come from the public `fcp-indi` S3 mirror of Narratives. The OpenNeuro copy only has raw scans. Fitting saves a checkpoint after every model, so an interrupted run picks up where it stopped.

Outputs go to `results/`: `summary.json`, a per-parcel table `parcels.csv`, and figures (brain maps, layer curves, modality bars, ceiling scatter).

On Google Colab: switch the runtime to GPU, then run the same commands with a `!` in front.

**Check the timing before trusting anything.** `check-alignment` correlates word rate with the most reliable parcels at every lag. With correct onsets the peak sits at about +3 TRs (the hemodynamic delay). If not, it prints the shift to add in `stimulus_onset_s` in the config.

This mattered here. Using the onsets in the BIDS `events.tsv` files, only pieman peaked at +3 TRs: tunnel and lucy peaked about 2 TRs early and prettymouth 3 TRs late, outside the model's delay window. The corrected onsets in `configs/default.yaml` put all four stories at +3.

## Validation on synthetic data

`narrenc demo` builds data with a planted answer: "Language" parcels are driven by layer 1, "Default" parcels by layer 4, "Auditory" parcels by the audio features, and "Visual" parcels get pure noise. The pipeline has to recover all of that. The tests check that it does.

| Layer sweep | Feature sets | Model vs ceiling |
|---|---|---|
| ![](docs/demo/layer_curves.png) | ![](docs/demo/modality_bars.png) | ![](docs/demo/ceiling_scatter.png) |

These figures are synthetic and only show that the method recovers a known answer. Real results are below.

## Results (Narratives)

4 stories (pieman, tunnel, lucy, prettymouth), 14 to 15 subjects each, about 54 minutes of speech and 2,160 TRs per subject. Every number below is on held-out data.

**Language model features predict brain activity across most of the cortex.** With GPT-2 layer 8, 299 of 400 parcels are significant (circular-shift permutation test, FDR q < .05). The best parcels reach r = 0.48, in left and right superior temporal cortex, the classic language areas. Mean r across significant parcels is 0.20.

![Held-out prediction accuracy](docs/results/brain_r.png)

**Middle-to-late layers work best, and the last layer is worse.** Prediction rises from the embedding layer to a peak around layers 8 to 9, then falls off toward layer 12 in every network. This matches published results with GPT-style models: the final layers specialize in predicting the next word and lose some of the meaning-level information the brain tracks. Default mode and frontoparietal control networks are predicted best throughout.

![Layer curves](docs/results/layer_curves.png)

Each parcel's best layer is shown below. Earlier layers tend to win near auditory cortex, and deeper layers in parietal, precuneus and prefrontal regions. The network-level differences are small, though (mean preferred layer 7.2 to 9.1), so I treat this map as suggestive at this sample size.

![Preferred layer](docs/results/brain_preferred_layer.png)

**Acoustic and semantic features explain different things.** wav2vec 2.0 features beat GPT-2 in 37 somatomotor-network parcels, which is where auditory cortex sits in this atlas. GPT-2 wins clearly in default, control and visual networks. Across significant parcels, variance partitioning gives 0.026 unique to semantic features, 0.013 unique to acoustic features and 0.022 shared (in squared-correlation units). Combining the two helps most in somatomotor and salience networks, and slightly hurts in visual and dorsal attention networks, where the acoustic block mostly adds noise (see Limitations).

![Feature sets](docs/results/modality_bars.png)

**Generalizing to a new person is harder.** Predicting a subject the model never saw, listening to a story it never saw, gives a mean r of 0.07 in significant parcels, against a noise ceiling of 0.20. That's a median of 35% of the ceiling (41% in the 10% most reliable parcels). So the model captures a real share of the stimulus-driven signal, but most of what is shared across people is still unexplained.

![Model vs ceiling](docs/results/ceiling_scatter.png)

Full per-parcel numbers are in [`docs/results/parcels.csv`](docs/results/parcels.csv).

## Design choices

- **Parcels, not voxels.** 400 parcels keep the problem small enough to run on a laptop and make results comparable across subjects with no extra alignment step.
- **Group-mean training.** Averaging subjects before fitting removes a lot of noise. The held-out-subject test then checks that the model is not just fitting the group.
- **Block scaling for joint models.** When feature sets are combined, each block is scaled by 1/sqrt(width) so 768 GPT-2 dimensions do not drown out a 2-dimensional baseline under one shared ridge penalty.
- **Variance partitioning on squared held-out correlations.** Raw held-out R² came out negative in many parcels even where r was clearly positive, because ridge shrinks the predictions. Partitioning on signed r² avoids that.
- **Noise ceiling = sqrt(mean pairwise ISC).** Leave-one-out ISC underestimates the ceiling because the "others" average still contains noise. If each subject is shared signal plus independent noise, the square root of the pairwise ISC is the correlation between one subject and the true signal. There's a test that checks this.

## Limitations

- Choosing the "best" layer and testing it on the same stories is mildly optimistic. A stricter version would select the layer inside the cross-validation loop.
- Block scaling is a rough stand-in for banded ridge regression, which learns a separate penalty per feature set.
- One run per subject per story is used. Subjects who heard a story twice contribute only their first run.
- 15 subjects per story out of the 40 to 80 available. More subjects would raise the group-level signal and tighten the layer map.
- Significance is tested on group-averaged data, which is much less noisy than single subjects. That is why even visual cortex reaches significance with small r. The held-out-subject numbers are the more conservative measure.
- Story onsets were corrected using the brain data itself (see the timing check). The correction uses only word rate, not the GPT-2 features, but it is still a data-driven choice.
- The Schaefer atlas is in FSL MNI space while the data are in MNI152NLin2009cAsym. The mismatch is small at parcel scale but not zero.

## Layout

```
scripts/download_narratives.py   fetch the data subset over HTTPS
src/narrenc/
  alignment.py   word timing, Lanczos resampling
  features.py    baselines, GPT-2 layers, wav2vec layers
  design.py      z-scoring, FIR delays
  encoding.py    SVD ridge, nested leave-one-story-out CV, permutation tests, FDR
  ceiling.py     ISC and noise ceiling
  analysis.py    the full analysis pipeline and the timing check
  data.py        Narratives file discovery, parcellation, caching
  plotting.py    figures and brain maps
  synthetic.py   data with a known answer for tests and demo
  cli.py         command line
```

## Data and references

- Nastase, S. A., et al. (2021). The "Narratives" fMRI dataset for evaluating models of naturalistic language comprehension. *Scientific Data*, 8, 250.
- Huth, A. G., et al. (2016). Natural speech reveals the semantic maps that tile human cerebral cortex. *Nature*, 532, 453-458.
- Schaefer, A., et al. (2018). Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI. *Cerebral Cortex*, 28, 3095-3114.

## Author

Badal Gupta · [GitHub](https://github.com/badalgupta-ai) · [LinkedIn](https://www.linkedin.com/in/badal-gupta-1a9590216) · [contact.badalg@gmail.com](mailto:contact.badalg@gmail.com)
