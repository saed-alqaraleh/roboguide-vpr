# Data access, provenance and release conditions

Indoor: 269 unique images after six duplicate copies are removed; 236 references, 33 queries, 11 rooms. The 214/22 router training/validation manifests partition the references. Obtain the original photos from the authorized dataset custodian; match filenames and byte hashes in manifests/indoor. Do not substitute other images. Permission for public indoor photograph distribution is not yet confirmed; none are included.

Synthesized Nordland: use summer references and winter queries, 1,622 unique frame identities each. Obtain the exact synthesized subset and original release dictionaries from their upstream distributors; see https://github.com/Ahmedest61/CNN-Region-VLAD-VPR and the benchmark paper at https://repository.essex.ac.uk/26329/1/08944012.pdf. Place images in data/nordland/summer and data/nordland/winter, and the two Synthesized_Nordland_200_128.pkl and Synthesized_Nordland_400_256.pkl releases at the dataset root. Verify the documented hashes and identities; do not load arbitrary untrusted pickle files. Original frame rights and NRK credit conditions need confirmation before any frame redistribution. No frames are included.

Places365 initialization: acquire the exact ResNet-18 weights from the official Places365 project; the source records its historical download endpoint. Patch-NetVLAD uses the official storage preset, Mapillary WPCA128 checkpoint, commit d7fc6e874e54f18a71e19eaa01f92313177060a3, global top 100 and local reranking. Use upstream software and weight terms rather than assuming the code license covers weights. No third-party weights, repositories, image vectors or descriptor caches are distributed.

## License and reuse

The original RoboGuide software (including the original source code, verification and experiment scripts, tests, configuration files, and associated software documentation) is released under the [MIT License](../LICENSE), SPDX identifier `MIT`.

The software license does not grant additional redistribution or reuse rights for research data, derived experimental records, reference/query manifests, numerical figures, third-party software, pretrained weights, fitted checkpoints, or original photographs. These materials retain their applicable rights and terms; no separate open-data license is granted by this release. Third-party resources must be acquired and used under their own terms.

Before any new run, validate the images:
```bash
python scripts/verify_data.py indoor --references data/indoor --queries data/indoor
python scripts/verify_data.py nordland --references data/nordland/summer --queries data/nordland/winter
```

The historical route-level and 17 Places numbers are transcribed in results/legacy_manuscript_values.csv with their historical provenance status; they are not newly verified against raw predictions.

The historical indoor and seasonal Places365 initialization SHA-256 is
`2f4759217d470da2b803f8f66cd4488a066406b555a5fb95ee9a4663f9f05588`.
Use only a trusted local copy. The supported regeneration wrapper requires this
fingerprint, rather than automatically downloading a checkpoint.

The [source provenance map](SOURCE_PROVENANCE.csv) gives original and released
hashes for staged source and numerical records.
