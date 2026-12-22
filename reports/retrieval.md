# Retrieval evaluation

Run: 2026-11-05T02:01:55+00:00

Corpus: 745 PEPs, 17933 chunks after deduplication. Embedding: `BAAI/bge-small-en-v1.5` (384 dimensions), cosine distance, HNSW index.
Questions: 50 (31 paraphrase, 19 keyword). Evaluation depth: top 5. RRF constant: 60. Refusal threshold: 0.68 best cosine similarity.

## Results

| Method | Recall@1 | Recall@5 | MRR | Section recall@5 | p50 latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Lexical (ts_rank) | 0.360 | 0.500 | 0.417 | 0.280 | 4.1 |
| Vector (cosine, HNSW) | 0.700 | 0.940 | 0.801 | 0.560 | 4.5 |
| Hybrid (RRF, k=60) | 0.660 | 0.940 | 0.777 | 0.580 | 9.6 |
| Hybrid + lexical fallback | 0.660 | 0.940 | 0.777 | 0.580 | 8.3 |

Latency is retrieval only: query embedding plus SQL, median over the question set, measured after one warm-up query per method.

## Refusal check

5 of 5 out-of-corpus questions refused at threshold 0.68.

| Question | Best cosine | Refused |
| --- | --- | --- |
| What is the capital of France? | 0.508 | yes |
| How do I bake sourdough bread at home? | 0.583 | yes |
| Who won the 2018 FIFA World Cup? | 0.613 | yes |
| What is the boiling point of mercury? | 0.579 | yes |
| How do I change a car tyre? | 0.638 | yes |

## Per-question rank of the gold PEP

| ID | Gold PEP | Question | Lexical | Vector | Hybrid | Hybrid + fallback |
| --- | --- | --- | --- | --- | --- | --- |
| q001 | 8 | Should Python code use tabs or spaces for indentation? | 3 | 1 | 1 | 1 |
| q002 | 8 | What is the recommended maximum line length for Python code? | miss | 1 | 1 | 1 |
| q003 | 8 | Where should imports be placed in a Python source file? | miss | 1 | 1 | 1 |
| q004 | 8 | What naming convention does PEP 8 recommend for class names? | miss | miss | miss | miss |
| q005 | 20 | What does the Zen of Python say is better than complex? | miss | 2 | 2 | 2 |
| q006 | 257 | What should a one-line docstring look like? | 1 | 1 | 1 | 1 |
| q007 | 257 | How is a multi-line docstring structured? | miss | 1 | 1 | 1 |
| q008 | 484 | How do you express that a type hint can also be None? | miss | 1 | 1 | 1 |
| q009 | 572 | What does the walrus operator do? | 3 | 2 | 3 | 3 |
| q010 | 518 | Which table in pyproject.toml declares the build requirements? | miss | 1 | 2 | 2 |
| q011 | 634 | What keywords does structural pattern matching use? | miss | miss | miss | miss |
| q012 | 492 | How do you declare a native coroutine function? | 1 | 1 | 1 | 1 |
| q013 | 519 | Which special method makes an object usable as a file system path? | miss | 2 | 2 | 2 |
| q014 | 526 | How do you annotate a variable without assigning a value? | 1 | 3 | 1 | 1 |
| q015 | 405 | What command creates a virtual environment with the venv module? | 1 | 1 | 1 | 1 |
| q016 | 435 | How do you define an enumeration class with the enum module? | 1 | 1 | 1 | 1 |
| q017 | 443 | Which decorator creates a single-dispatch generic function? | miss | 1 | 1 | 1 |
| q018 | 544 | How do you define a structural protocol class? | 1 | 1 | 1 | 1 |
| q019 | 557 | Which method runs after a dataclass is initialized? | miss | 1 | 1 | 1 |
| q020 | 562 | How can a module provide a fallback for missing attributes? | miss | 2 | 2 | 2 |
| q021 | 585 | Can built-in collection types be used as generics in type hints? | miss | 1 | 1 | 1 |
| q022 | 589 | How do you declare a TypedDict with class syntax? | miss | 2 | 4 | 4 |
| q023 | 604 | How do you write a union type in Python 3.10? | miss | 1 | 2 | 2 |
| q024 | 616 | Which string methods remove a prefix or a suffix? | 1 | 1 | 1 | 1 |
| q025 | 618 | What does zip(strict=True) do? | 2 | 1 | 1 | 1 |
| q026 | 654 | How do you catch exception groups? | 1 | 1 | 1 | 1 |
| q027 | 657 | What do the caret markers in a traceback show? | miss | 1 | 1 | 1 |
| q028 | 660 | How do editable installs work for pyproject.toml builds? | miss | 2 | 2 | 2 |
| q029 | 668 | Which marker file makes pip refuse to install into an environment? | miss | 1 | 1 | 1 |
| q030 | 673 | What does typing.Self represent? | miss | 1 | 1 | 1 |
| q031 | 517 | Which PEP 517 hook builds a wheel? | 1 | 4 | 2 | 2 |
| q032 | 621 | Which pyproject.toml table holds the project metadata? | miss | 2 | 2 | 2 |
| q033 | 586 | What is typing.Literal used for? | 3 | 5 | 3 | 3 |
| q034 | 647 | What is typing.TypeGuard? | miss | 1 | 3 | 3 |
| q035 | 628 | What is math.tau? | 1 | 1 | 1 | 1 |
| q036 | 646 | What is TypeVarTuple? | 3 | 2 | 3 | 3 |
| q037 | 680 | Which standard library module parses TOML? | 1 | 1 | 1 | 1 |
| q038 | 688 | Which dunder methods implement the buffer protocol in Python classes? | miss | 1 | 1 | 1 |
| q039 | 695 | What is the PEP 695 type parameter syntax? | miss | miss | miss | miss |
| q040 | 702 | Which decorator marks a function as deprecated? | 1 | 1 | 1 | 1 |
| q041 | 736 | What is the f(x=) shorthand for keyword arguments? | miss | 1 | 1 | 1 |
| q042 | 742 | What is typing.TypeIs? | 1 | 1 | 1 | 1 |
| q043 | 749 | What is annotationlib? | 2 | 1 | 1 | 1 |
| q044 | 753 | How are project URLs standardized in core metadata? | 1 | 1 | 1 | 1 |
| q045 | 750 | What is a t-string? | 2 | 4 | 4 | 4 |
| q046 | 678 | How do you add a note to an exception? | 1 | 1 | 1 | 1 |
| q047 | 692 | How do you type **kwargs with a TypedDict? | 1 | 1 | 1 | 1 |
| q048 | 701 | What changed about f-strings in Python 3.12? | miss | 1 | 1 | 1 |
| q049 | 703 | How can CPython run without the global interpreter lock? | 1 | 1 | 1 | 1 |
| q050 | 735 | What is the [dependency-groups] table in pyproject.toml? | 1 | 1 | 1 | 1 |
