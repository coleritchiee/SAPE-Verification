# SAPE Verification
## Manika Baddam, Sonia Rai, Cole Ritchie

### SAPE GitHub: https://github.com/amirhertz/SAPE/tree/main

### Code and AI Usage:
The code was mostly copied from the SAPE GitHub with some alteration. The major changes had to do with the recording and processing of the images and their corresponding PSNRs. The modified state of the code will create 45 models for each image in .assets/images, each with different methods, seeds, and standard deviations. The section of the code that compacts the results into a csv during runtime and the section that parses the csv later was written with AI assistance.

### Confirmation of results:
To verify the reported results of the models we trained, the following can be run:
```
python eval_2d.py
```

Models can be trained by running:
```
python tasks_image_2d.py
```
and the PSRNs can be reported by running:
```
python eval_2d.py
```

