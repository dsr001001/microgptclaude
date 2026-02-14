"""
Inference script for microGPT trained model.
Loads the saved model and generates text given a prompt.

Usage:
    python3 inference.py                          # generate random samples
    python3 inference.py --prompt "Prince And"    # generate continuation of prompt
    python3 inference.py --temp 0.5               # lower temperature = less random
    python3 inference.py --samples 5              # number of samples to generate
"""

import math
import random
import pickle
import sys

random.seed(42)

# Load model
with open('model.pkl', 'rb') as f:
    ms = pickle.load(f)

uchars = ms['uchars']
BOS = ms['BOS']
vocab_size = ms['vocab_size']
n_embd = ms['n_embd']
n_head = ms['n_head']
n_layer = ms['n_layer']
block_size = ms['block_size']
head_dim = ms['head_dim']

class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')
    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))
    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

# Rebuild state_dict with Value objects
state_dict = {}
for k, mat_data in ms['state_dict_data'].items():
    state_dict[k] = [[Value(v) for v in row] for row in mat_data]

def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms_val = sum(xi * xi for xi in x) / len(x)
    scale = (ms_val + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values):
    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)
    for li in range(n_layer):
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))]
            attn_weights = softmax(attn_logits)
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]
    logits = linear(x, state_dict['lm_head'])
    return logits

def generate(prompt="", temperature=0.8, max_len=None):
    if max_len is None:
        max_len = block_size
    keys_cache = [[] for _ in range(n_layer)]
    values_cache = [[] for _ in range(n_layer)]

    # Start with BOS
    token_id = BOS
    sample = []
    pos = 0

    # If there's a prompt, feed it through first
    if prompt:
        prompt_tokens = [BOS] + [uchars.index(ch) for ch in prompt if ch in uchars]
        for i, tid in enumerate(prompt_tokens):
            logits = gpt(tid, i, keys_cache, values_cache)
            pos = i + 1
        token_id = prompt_tokens[-1]
        sample = list(prompt)
        # Generate from the last logits
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            return ''.join(sample)
        sample.append(uchars[token_id])
        pos += 1

    # Continue generating
    for pos_id in range(pos, max_len):
        logits = gpt(token_id, pos_id, keys_cache, values_cache)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])

    return ''.join(sample)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='microGPT inference')
    parser.add_argument('--prompt', type=str, default='', help='Prompt text to continue')
    parser.add_argument('--temp', type=float, default=0.8, help='Temperature (0,1]')
    parser.add_argument('--samples', type=int, default=5, help='Number of samples')
    args = parser.parse_args()

    print(f"Generating with temperature={args.temp}, prompt='{args.prompt}'")
    print("---")
    for i in range(args.samples):
        text = generate(prompt=args.prompt, temperature=args.temp)
        print(f"sample {i+1}: {text}")
        print()
