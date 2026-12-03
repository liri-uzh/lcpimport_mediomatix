"""
pipeline.py
"""

import argparse
import json
import os
import re

from tqdm import tqdm
# LCP module to build corpora
from lcpcli.builder import Corpus

# Romansh tokenizer designed by Not Soliva
from tokenizer import SENTINEL, tokenize_text

IDIOM_KEYS = ("rm-sursilv", "rm-sutsilv", "rm-surmiran", "rm-puter", "rm-vallader")

def get_corpus_configuration():
    return {
        "document": "Book",
        "authors": "Zachary William Hopton, Jannis Vamvas, Andrin Büchler, Anna Rutkiewicz, Rico Cathomas, Rico Sennrich",
        "institution": "University of Zurich, Department of Computational Linguistics",
        "description": "Release of the Mediomatix corpus, prepared by UZH and PHGR, to be used for research purposes only. Each segment is presented as part of a multi-parallel alignment. Includes the following idioms: Sursilvan (rm-sursilv), Sutsilvan (rm-sutsilv), Surmiran (rm-surmiran), Puter (rm-puter) and Vallader (rm-vallader)",
        "date": "2026",
        "revision": 1.0,
        "url": "https://huggingface.co/datasets/ZurichNLP/mediomatix",
        "license": "cc-by-nc-sa"
    }

def dict_from_lines(lines):
    ret = {}
    for l in tqdm(lines, desc=f"Compiling the JSONL lines", unit="line"):
        o = {}
        try:
            o = json.loads(l)
        except:
            pass
        if not o:
            continue
        book = o.get("book")
        if not book:
            continue
        chapter = o.get("chapter")
        if not chapter:
            continue
        book_ret = ret.setdefault(book, {})
        chapter_ret = book_ret.setdefault(chapter, [])
        alignment = {}
        for idiom in IDIOM_KEYS:
            if not o.get(idiom):
                continue
            text = o[idiom]
            text = re.sub("</?[^>]*>", "", text)
            text = tokenize_text(text)
            if not text:
                continue
            alignment[idiom] = text
        chapter_ret.append(alignment)
    return ret


def build_corpus(books):
    corpus_configuration = get_corpus_configuration()
    corpus = Corpus("Mediomatix", **corpus_configuration)
    for bcode, book in tqdm(books.items(), desc=f"Processing {len(books)} books", unit="book"):
        schoolyear, volume, source = re.split("[._]", bcode)
        b = corpus.Book(code=bcode, schoolyear=schoolyear, volume=volume, source="workbook" if source == "wb" else "commentary")
        for ccode, chapter in tqdm(book.items(), desc=f"Processing book {bcode}", unit="chapter", leave=False):
            c = b.Chapter(code=ccode)
            for alignment in chapter:
                a = c.Alignment()
                for idiom in IDIOM_KEYS:
                    if idiom not in alignment:
                        continue
                    s = a.Segment(idiom=idiom)
                    tokens = re.split(rf"[\s{SENTINEL}]+", alignment[idiom])
                    for token in tokens:
                        if not token:
                            continue
                        s.Token(token)
                    s.make()
                a.make()
            c.make()
        b.make()
    return corpus

def get_lines_from_file(file_path):
    content = ""
    with open(file_path, "r") as i:
        content = i.read()
    lines = [x.strip() for x in content.split("\n") if x.strip()]
    return lines


def run_pipeline(input_path, output_path):
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)
    lines = []
    files = [os.path.join(input_path, f) for f in os.listdir(input_path) if f.lower().endswith(".jsonl")]
    print(f"Found {len(files)} JSONL files in {input_path}.")
    for f in (pbar := tqdm(files, leave=False)):
        pbar.set_description(f"Reading {f}")
        lines += get_lines_from_file(f)
    books = dict_from_lines(lines)
    corpus = build_corpus(books)
    corpus.make(output_path)
    print(f"All books processed and corpus files generated in {output_path}.")
    return corpus


# =========================================================
# ENTRY POINT
# =========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="input")
    parser.add_argument("--output", default="output")

    args = parser.parse_args()

    run_pipeline(
        input_path=args.input,
        output_path=args.output,
    )
