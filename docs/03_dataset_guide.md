# NSL23 dataset guide

Sources: the dataset paper on PubMed Central (https://pmc.ncbi.nlm.nih.gov/articles/PMC10847474/) and the Zenodo record (https://zenodo.org/records/10478554). Check these facts yourself when you open the files. A few details in the paper are inconsistent (noted below).

## Basic facts

| Item | Value |
|---|---|
| Name | Nepali Sign Language – Consonant and Vowel (NSL23) |
| Paper | Sunuwar, J., Borah, S. and Kharga, A. (2024) *Data in Brief*, 53, 110080 |
| Download | Zenodo v2, DOI 10.5281/zenodo.10478554 |
| Licence | CC BY 4.0 (you must credit the authors; you may adapt the data) |
| Videos | 630 (516 consonant, 114 vowel) |
| Gestures | 1,205 (971 consonant, 234 vowel) |
| Classes | 36 consonants + 13 vowels |
| Signers | 14 volunteers, S1–S14. Experts: S3, S4, S5, S6, S14. The other 9 are beginners. |
| Hand | Right hand only, next to the face |
| Cameras | Nikon D3200 (1280×720) and iPhone 7 Plus |
| Format | .mov files, 1–5 s for one letter; "all" videos with every letter run 14 s to 4.5 min |
| Consent | Written consent from all volunteers (scanned copy in the paper's supplementary files) |

## Files on Zenodo (total ≈ 10.3 GB)

| File | Size |
|---|---|
| Details Dataset.docx | 2.4 MB, a table describing every video |
| NSL_Consonant_Part_1.zip | 3.5 GB |
| NSL_Consonant_Part_2.zip | 3.8 GB |
| NSL_Consonant_Part_3.zip | 2.5 GB |
| NSL_Vowel.zip | 622.5 MB |

The local runner uses the existing 216 clips. No Colab transfer is needed.

## Folder names tell you the signer and setting

Pattern described in the paper:

```
S<number>_NSL_<Consonant|Vowel>_<Bright|Dark|Prepared|Unprepared|RealWorld>[_Cropped]
```

- **S-number** = which volunteer. This is what makes the signer-independent split possible.
- **Bright / Dark** = indoor room lights on / off.
- **Prepared** = black chart paper behind the signer. **Unprepared** = normal background. **RealWorld** = indoor and outdoor scenes.
- **Cropped** = a cropped copy of the same videos. ⚠️ Don't put a video and its cropped copy on different sides of the split. Treat them as the same signer (they are).

Video file names follow tables 3 and 4 in the paper (letter codes). Open `Details Dataset.docx` and write the mapping from file name to letter into `data/splits/label_map.csv` (notebook 01).

## Known issues (useful for your evaluation section)

- Only 14 signers, and they contribute unevenly. Some have only one video.
- Some volunteers' data appears twice (as cropped copies).
- Table numbering errors in the paper; S12 has 35 videos where others have 36.
- Expert experience is described two ways in the paper ("5 to 25 years" vs ">25 and >5 years").
- Some vowels involve movement, so one frame isn't enough. That's why the project starts with the 36 consonants.

## Split plan

Use the [pilot inventory](pilot_inventory.csv). Each fold holds out one person for testing and another for validation. Train on the other two. Join by the entire relative path, since filenames recur across lighting conditions. Map raw codes by folder against Table 3 before exporting `data/splits/label_map.csv`. Check both `.MOV` and `.mov`.

## Frames per video

Sample at 20%, 35%, 50%, 65% and 80% of each clip. Save the source clip ID with each frame. Keep all five in the same partition within each fold. See [evaluation rules](08_coursework_audit.md).
