# makemore MLP: character-level language model

An MLP that learns from about 32,000 names (`names.txt`) and generates new names, one character at a time. Built while working through Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) lecture (part 2), following Bengio et al. 2003, *A Neural Probabilistic Language Model*.

It follows on from my [bigram model](https://github.com/jwu30/makemore-bigram), which only looked at one previous character.

## Model

```
previous 3 characters ─▶ embedding (27 × 10) ─▶ concat (30) ─▶ tanh hidden layer (200) ─▶ softmax (27) ─▶ next character
```

- Each character has a learned 10-dimensional embedding
- The embeddings of the previous 3 characters are concatenated and passed through a tanh hidden layer of 200 neurons
- 11,897 parameters in total
- Trained with cross-entropy loss and mini-batch gradient descent (batch 32, 200k steps); the learning rate drops from 0.1 to 0.01 halfway through
- Data split 80/10/10 into training, validation (dev) and test sets

## Results

| Split | Loss (negative log likelihood) |
|-------|------|
| Train | 2.128 |
| Dev   | 2.170 |
| Test  | 2.167 |

For comparison, the bigram model reaches about 2.45. Train and dev losses are close, so the model isn't overfitting.

![Training loss](loss.png)

Sample names from the trained model:

```
carlah, amille, khirmy, kheety, skandane, mahuen, kaeli, nellara, kaleigh, quinn, salin, alianni
```

## Run

```bash
pip install -r requirements.txt
python makemore_mlp.py
```

Training takes a few minutes on a CPU.
