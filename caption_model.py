"""A small ResNet image encoder and LSTM caption decoder."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ImageEncoder(nn.Module):
    """Turn an image into a vector using an ImageNet-pretrained ResNet-18."""

    def __init__(self, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        network = resnet18(weights=weights)
        self.feature_size = network.fc.in_features
        network.fc = nn.Identity()
        self.network = network

        # This course example uses ResNet as a fixed feature extractor.
        for parameter in self.network.parameters():
            parameter.requires_grad = False

    def forward(self, images):
        return self.network(images)


class CaptionDecoder(nn.Module):
    """Use an LSTM plus fully connected ANN layers to predict caption words."""

    def __init__(self, feature_size, vocabulary_size, embedding_size=256, hidden_size=512):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_size)
        # These Linear layers are fully connected ANN layers. They transform
        # the CNN image vector into the LSTM's starting hidden and cell states.
        self.initial_hidden = nn.Linear(feature_size, hidden_size)
        self.initial_cell = nn.Linear(feature_size, hidden_size)
        self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        # The output layer is another fully connected ANN layer.
        self.output = nn.Linear(hidden_size, vocabulary_size)
        self.dropout = nn.Dropout(0.2)

    def initial_state(self, image_features):
        hidden = torch.tanh(self.initial_hidden(image_features)).unsqueeze(0)
        cell = torch.tanh(self.initial_cell(image_features)).unsqueeze(0)
        return hidden, cell

    def forward(self, image_features, caption_inputs):
        embedded_words = self.dropout(self.embedding(caption_inputs))
        state = self.initial_state(image_features)
        lstm_output, _state = self.lstm(embedded_words, state)
        return self.output(lstm_output)

    def step(self, word_ids, state):
        embedded_word = self.embedding(word_ids).unsqueeze(1)
        lstm_output, next_state = self.lstm(embedded_word, state)
        logits = self.output(lstm_output.squeeze(1))
        return logits, next_state


class CNNLSTMCaptioner(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        embedding_size=256,
        hidden_size=512,
        pretrained=False,
    ):
        super().__init__()
        self.encoder = ImageEncoder(pretrained=pretrained)
        self.decoder = CaptionDecoder(
            feature_size=self.encoder.feature_size,
            vocabulary_size=vocabulary_size,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
        )

    def forward(self, images, caption_inputs):
        image_features = self.encoder(images)
        return self.decoder(image_features, caption_inputs)
