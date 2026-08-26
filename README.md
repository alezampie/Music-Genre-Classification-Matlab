# Music Genre Classification (MATLAB)

Project developed for the Artificial Intelligence for Music course, Music Information Retrieval module. The main script for execution is `progetto.m`.

**Documentation:** [Documentation.pdf](Documentation.pdf)

## Dataset and Preprocessing
The dataset consists of three music genres: Metal, Electronic, and Pop. For each genre, there are 3 songs for the training phase and 3 songs for the testing phase (not included in github, but path preserved).

Before feature extraction, the `stereo_to_mono_from_path` function converts the audio files to mono. If a file is stereo, it sums the channels, divides by 2, and overwrites the original file. This step is mandatory to correctly extract MFCCs and CHROMA features.

## Feature Extraction
The system extracts MFCCs and CHROMA features for both the TRAIN and TEST datasets:
*   `extract_from_path`: extracts MFCCs by calling the `extractMFCCs` function on each file in the specified path.
*   `extract_from_path_chroma`: extracts CHROMA features by calling the `chroma_features` function.

The two feature groups (MFCCs + CHROMA) are then merged into a single matrix, labeled, and normalized.

## Classification Models
Two different machine learning models were built and evaluated using MFCCs only, CHROMA only, and the combination of both:

*   **k-Nearest Neighbours (kNN):** Evaluated with k values of 1, 5, 10, and 20. The best classification result was achieved using only MFCCs with k=20, yielding a recognition rate of 42.79%.
*   **Decision Tree (DT):** The best result was also achieved using only MFCCs, with a recognition rate of 38.96%.

Confusion matrices are generated for the best configurations to visualize the predicted vs. true classes.

## Noise Robustness Testing
To test the models' robustness, background noise (`babble.mp3`) is superimposed on the test files using the `create_noisy_data` function. This function resamples the noise to match the original song's sampling frequency and concatenates the noise if the song is longer. The noisy signals are normalized to prevent clipping and saved with a "_noisy" suffix.

Features are extracted again from the noisy dataset and tested on the previously trained best models. The addition of noise causes a performance drop:
*   **kNN (MFCCs, k=20) on noisy data:** Recognition rate dropped to 39.67%.
*   **DT (MFCCs) on noisy data:** Recognition rate dropped to 38.71%.

A `waitbar` is implemented throughout the code execution to display the progress of the main operations.
