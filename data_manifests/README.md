# Split manifests

Which songs went where. These are the committed record of the paper's
train/test split, carried here so a reader can audit the split decisions
**without the audio** — and in particular can verify the paper's claim that
"the training set excludes tracks shared with the MedleyDB evaluation set."

No audio is redistributed. These files hold song identifiers only: titles for
MUSDB18-HQ and MedleyDB, dataset-internal UUIDs for MoisesDB. Obtain the
corpora from their own sources under their own licences — all three are
non-commercial, two with ShareAlike. See [`../NOTICE`](../NOTICE).

| file | what it records |
|---|---|
| `moises_train_239.json` | the MoisesDB training pool |
| `musdb_train_135.json` | the MUSDB18-HQ training pool, **plus the 15 tracks excluded for overlapping MedleyDB** |
| `medley_test_nonclassical.json` | the MedleyDB candidates after excluding classical |
| `eval_clips_frozen_songs.json` | the frozen 23-song evaluation spine every published result was scored against |

## The overlap exclusion

MUSDB18-HQ contains 46 MedleyDB tracks. Since MedleyDB is the evaluation
corpus, any shared track would be training on the test set.
`musdb_train_135.json` records the 15 exclusions this produced under
`excluded_overlap`, each as the pair of names it was matched on — the two
corpora spell the same song differently, so the mapping is explicit rather
than inferred from a string match at read time:

```json
{"musdb": "train/Alexander Ross - Goodbye Bolero",
 "medley": "AlexanderRoss_GoodbyeBolero"}
```

`tests/unit/test_grouping.py::test_no_train_test_song_overlap` asserts the
training pools and the evaluation spine are disjoint after this mapping is
applied.

## The paper's counts

The paper reports training synthesis over "236 MoisesDB and 134
MUSDB18-HQ songs" and evaluation over "23 selected songs". The pools here hold
239 and 135 — the pool is what was *available* after the overlap exclusion;
the per-corpus counts in the paper are what survived generation, since a song
yielding no retained state contributes nothing. The frozen 23-song spine is
the evaluation set exactly.
