# Neural Machine Translation Project

A comprehensive implementation of Sequence-to-Sequence (Seq2Seq) models with attention mechanisms for Neural Machine Translation (NMT). This project explores different architectures and approaches to machine translation using deep learning techniques.

## Project Overview

This project implements various neural machine translation models, focusing on:
- Seq2Seq architecture with attention mechanisms
- LSTM-based encoder-decoder models
- Multiple language pair translations (Hindi-English, French-English, Spanish-English)
- Different attention mechanisms implementation and comparison

## Repository Structure

```
.
├── Week 1/
│   ├── Research Papers
│   │   ├── 1409.3215.pdf (Sequence to Sequence Learning)
│   │   ├── 1804.09849.pdf
│   │   └── cs224n-2019-notes06-NMT_seq2seq_attention.pdf
│   ├── Implementation Tutorials
│   │   ├── nmt_with_attention.ipynb (TensorFlow Implementation)
│   │   └── seq2seq_translation_tutorial.ipynb (PyTorch Implementation)
├── Week 2/
│   ├── data.csv
│   ├── Hindi_English_Truncated_Corpus.csv
│   ├── Model.ipynb (Main Model Implementation)
│   └── NMT_testing.ipynb (Model Testing and Evaluation)
```

## Model Architecture

The project implements multiple variants of Neural Machine Translation models:

1. **Sequence-to-Sequence with Attention**
   - Encoder: Bidirectional RNN/LSTM network
   - Decoder: RNN/LSTM with attention mechanism
   - Attention: Bahdanau attention (additive attention)
   - Hidden size: 256 dimensions
   - Teacher forcing for training optimization

2. **Core Components**
   - Embedding layers for input processing
   - LSTM/GRU cells for sequence processing
   - Attention mechanism for better translation quality
   - Dense layers for output generation
   - Dropout for regularization

## Implementation Details

### Data Processing
- Tokenization and vocabulary building
- Sequence padding and batching
- Data cleaning and preprocessing
- Word embedding initialization

### Training Process
- Teacher forcing ratio: 0.5
- Optimizer: Adam
- Loss: Categorical Cross-entropy
- Batch processing for efficient training
- Validation split for monitoring progress

### Features
- Support for multiple language pairs
- Attention visualization capabilities
- Beam search for inference
- Model checkpointing and weight saving
- Interactive translation interface

## Getting Started

1. **Environment Setup**
   ```bash
   # Create a Python virtual environment
   python -m venv nmt_env
   source nmt_env/bin/activate  # On Unix/macOS
   
   # Install required packages
   pip install tensorflow torch pandas numpy matplotlib
   ```

2. **Running the Models**
   - For TensorFlow implementation: Open `Week 1/nmt_with_attention.ipynb`
   - For PyTorch implementation: Open `Week 1/seq2seq_translation_tutorial.ipynb`
   - For the main model: Open `Week 2/Model.ipynb`

## Model Testing and Results

The model can be tested using the `NMT_testing.ipynb` notebook in the Week 2 folder. It includes:
- Translation quality metrics
- Attention visualization
- Example translations
- Performance evaluation

## Acknowledgments

This project implementation is based on several research papers and tutorials:
- ["Sequence to Sequence Learning with Neural Networks"](https://arxiv.org/abs/1409.3215)
- ["Effective Approaches to Attention-based Neural Machine Translation"](https://arxiv.org/abs/1508.04025)
- CS224n Natural Language Processing course materials

## Future Work

- Implementation of Transformer architecture
- Support for more language pairs
- Improved attention mechanisms
- Better handling of rare words
- Model optimization for production deployment
