# Arabic AI Education Assistant

A Flask project with two course features:

1. Upload an image and produce an English caption with a ResNet-18 CNN and an LSTM, then translate it into Arabic.
2. Compare an Arabic student answer with a teacher's reference answer using Arabic normalization, TF-IDF, and cosine similarity.

The page controls are in English with smaller Arabic translations. The answer fields and generated caption are Arabic.

## Project files

- app.py: Flask page and request handling.
- answer_evaluator.py: Arabic cleanup, TF-IDF comparison, and score conversion.
- caption_model.py: ResNet-18 CNN encoder, LSTM decoder, and fully connected ANN layers.
- train_captioner.py: command-line entry point for training and validation.
- train_captioner_advanced.py: caches CNN features, splits by image into training and validation data, reports both losses, and saves the best validation checkpoint.
- captioning.py: caption generation and English-to-Arabic translation.
- templates/index.html and static/style.css: web page and styling.
- data/: Flickr8k images and captions for training.
- models/: trained model checkpoint.

## Concepts covered

- ANN: the decoder's fully connected Linear layers.
- CNN and computer vision: pretrained ResNet-18 extracts image features.
- RNN and LSTM: the LSTM generates the caption as a word sequence.
- NLP: Arabic normalization, TF-IDF vectorization, and cosine similarity.
- Translation: a pretrained English-to-Arabic translation model.
- Flask: connects the browser forms to the Python modules.

## Run locally on Windows

Install Python 3.10 or 3.11. Open this folder in VS Code, then create an environment and install the packages in the VS Code terminal:

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Start the app:

    .\.venv\Scripts\python.exe app.py

Open http://127.0.0.1:5000 in your browser.

## Train the image-caption model

Download and extract Flickr8k. For the Kaggle CSV copy, place its Images folder and captions.txt wherever convenient. The training command can use absolute paths.

The first training run downloads ResNet-18 weights and needs internet. The script holds out 15% of the images for validation, computes the frozen CNN features once, and saves the model with the best validation loss. This is more informative than training loss alone.

Run up to 20 epochs with early stopping:

    .\.venv\Scripts\python.exe train_captioner.py --images-dir "F:\flickr8\archive\Images" --captions-file "F:\flickr8\archive\captions.txt" --epochs 20 --patience 4

The script reports training and validation loss and saves the best checkpoint to models/captioner.pt. Training loss measures fit on examples used for learning. Validation loss checks examples from images held out from training; neither is a guarantee that every new photo will be captioned correctly.

The first caption request downloads the Helsinki-NLP English-to-Arabic translation model from Hugging Face. It is cached after download.

## How scoring works

The app removes Arabic diacritics and normalizes common letter variants. TF-IDF changes each answer into a vector of word weights. Cosine similarity compares the teacher and student vectors. A similarity of 0.78 becomes 7.8 out of 10.

This follows the requested baseline method. It estimates wording similarity, not perfect correctness; different but correct wording can receive a low score. A teacher should review results.

## Deploy to Vercel

Vercel can detect a Flask app from app.py and requirements.txt. It uses the Python runtime, so the local .venv and Flickr8k training data are not uploaded. The trained models/captioner.pt checkpoint is included by vercel.json and must exist before deployment. The requirements file selects CPU-only PyTorch wheels because Vercel runs this app on CPU; CUDA/GPU packages are not needed and make the function much larger.

The image upload is limited to 4 MB because Vercel Functions have a 4.5 MB request-body limit. Static CSS is in public/ so Vercel can serve it from its CDN.

To deploy:

1. Create an empty GitHub repository.
2. From this project folder, run git init, git add ., and git commit -m "Arabic AI education assistant".
3. Add the new GitHub repository as the origin remote, then push the main branch.
4. In Vercel, import that GitHub repository and deploy it. Vercel should detect the Flask app automatically.
5. In the Vercel project, add the environment variable VERCEL_SUPPORT_LARGE_FUNCTIONS=1 for Preview and Production, then redeploy. Vercel's Large Functions beta allows bundles up to 5 GB. The CPU-only PyTorch wheels reduce the bundle; the default CUDA-enabled PyTorch packages exceeded the standard limit.

The first image request may be slow because it downloads the English-to-Arabic translator model. The translation model cache is directed to /tmp, which is temporary and may be downloaded again on a new function instance.

Flickr8k is needed to train the model locally, not at runtime. Do not commit the Flickr8k dataset or .venv. The trained captioner.pt file is included in Git so the deployed app can load the CNN-LSTM model. This educational model can still produce incorrect captions or answer scores.
