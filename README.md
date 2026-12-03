# Mediomatix to LCP

This repository contains python scripts to process the Mediomatix dataset published at https://huggingface.co/datasets/ZurichNLP/mediomatix and prepare it for import in the LiRI Corpus Platform (LCP) at https://catchphrase.linguistik.uzh.ch/

## Description of the corpus

The original dataset provides aligned sets of Romansh segments taken from the books in the Mediomatix corpus; each segment comes in at most five Romansh idioms: Sursilvan, Sutsilvan, Surmiran, Puter and Vallader.

The structure of the LCP corpus closely reproduces that of the original dataset:

```
  Book      - code       [string]
   |        - schoolyear [number]
   |        - volume     [number]
   |        - source     ["workbook", "commentary"]
   v
Chapter     - code       [string]
   |            
   v
Alignment
   |
   v
 Segment    - idiom      ["rm-sursilv", "rm-sutsilv", "rm-surmiran", "rm-puter", "rm-vallader"]
   |            
   v
  Token     - form       [string]
```

Each `Book` instance contains multiple `Chapter` instances, which in turn contain multiple `Alignment` instances. Each `Alignment` instance contains up to 5 segments, one for each of the idioms; some alignments may contain less than 5 segments if no text for an idiom was present in the dataset. Each `Segment` contains multiple `Token` instances.

The codes on `Book` and `Chapter` come from the original dataset at https://huggingface.co/datasets/ZurichNLP/mediomatix

The `source` attribute on `Book` can have the value `workbook`, which indicates that the segments come from the student workbook, or `commentary`, which indicates that the segments come from the teacher's commentary.

## Pipeline

The entrypoint file is `pipeline.py` and is run as follows:

```python
python pipeline.py --input path/to/input/folder/ --output path/to/output/folder
```

It expects JSONL files in the input folder, downloaded from https://huggingface.co/datasets/ZurichNLP/mediomatix . The file `test.jsonl` is included here for references purposes.

The files generated in the output folder are ready to be uploaded to the LCP.
