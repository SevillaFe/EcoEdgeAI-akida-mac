# Data

The driving data were recorded with the Udacity self-driving car simulator (https://github.com/udacity/self-driving-car-sim):
7,748 time steps, three cameras (23,244 JPEG images, 320×160), `driving_log.csv` with columns
`center,left,right,steering,throttle,reverse,speed`.

Expected layout for the scripts:
```
data/udacity/driving_log.csv
data/udacity/IMG/center_*.jpg, left_*.jpg, right_*.jpg
```
The image paths in `driving_log.csv` are resolved by file name inside `IMG/`.

The full image set is too large for GitHub. It is archived at: <ZENODO DOI – to be added>.
`driving_log.csv` and the list of the 1,000 evaluation images (`raw/conversion/<name>_diagnosis.json`, key `image_files`) are included in this repository.
