# PestCLEF corpus report

## Inventory

- train: 110 text files; median length 2335 chars
- dev: 55 text files; median length 2432 chars
- test: 82 text files; median length 2440 chars
- ID overlap train/dev: 0
- ID overlap train/test: 0
- ID overlap dev/test: 0

## Dev graph statistics

- Documents: 55; missing text: []
- Empty graphs: 5/55 (9.1%)
- Edges: 656; per-document median 8.0; min 0; max 46
- Layout offsets beyond text length: []
- Invalid text-bound spans: 0

### Predicates

| Predicate | edges | documents |
|---|---:|---:|
| Located_in | 377 | 41 |
| Found_on | 106 | 38 |
| Occurs_on | 95 | 28 |
| Affects | 30 | 22 |
| Causes | 27 | 23 |
| Dispersed_by | 16 | 6 |
| Transmits | 5 | 5 |

### Text-bound entity types

| Type | mentions |
|---|---:|
| Location | 485 |
| Plant | 347 |
| Pest | 338 |
| Date | 217 |
| Disease | 148 |
| Dissemination_pathway | 48 |
| Vector | 32 |

Text-bound relation annotation types: {'Found_on': 181, 'Located_in': 567, 'Occurs_on': 134, 'Causes': 35, 'Transmits': 13, 'Affects': 74, 'Dispersed_by': 18}

### Most frequent normalized node strings

| Node | count |
|---|---:|
| xylellafastidiosa | 89 |
| banana | 78 |
| xylella | 74 |
| citrus | 56 |
| plantain | 44 |
| huanglongbing | 42 |
| olivetrees | 40 |
| cankerstain | 40 |
| coloredcanker | 40 |
| planetreecanker | 40 |
| hlb | 38 |
| bananas | 37 |
| diaphorinacitrikuwayama | 36 |
| citrusfruits | 31 |
| greening | 31 |
| panamadisease | 28 |
| orientalfruitfly | 26 |
| citrusplants | 25 |
| bananaplants | 23 |
| tr4 | 23 |

Edges with multiple subject/object forms: 514/656

### Schema types

The KG edges do not carry explicit node types. The relation domain/range constraints below are recovered from the text-bound relation argument roles and linked entity types.

Nonempty documents sharing identical normalized edge sets: 0 docs across 0 repeated signatures.

## Train graph statistics

- Documents: 110; edges: 1374; empty graphs: 8
- Predicate counts: Located_in=781, Found_on=233, Occurs_on=209, Affects=50, Causes=44, Dispersed_by=32, Transmits=25

### Relation type constraints from text-bound annotations

| Relation | Subject types | Object types |
|---|---|---|
| Affects | Disease | Plant |
| Causes | Pest | Disease |
| Dispersed_by | Disease, Pest | Dissemination_pathway |
| Found_on | Pest, Vector | Dissemination_pathway, Plant |
| Located_in | Disease, Dissemination_pathway, Pest, Plant, Vector | Location |
| Occurs_on | Disease, Dissemination_pathway, Pest, Plant, Vector | Date |
| Transmits | Vector | Disease, Pest |
