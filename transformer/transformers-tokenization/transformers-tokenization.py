import numpy as np
from typing import List, Dict

class SimpleTokenizer:
    """
    A word-level tokenizer with special tokens.
    """
    
    def __init__(self):
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: Dict[int, str] = {}
        self.vocab_size = 0
        
        # Special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
    
    def build_vocab(self, texts: List[str]) -> None:
        """
        Build vocabulary from a list of texts.
        Add special tokens first, then unique words.
        """
        # YOUR CODE HERE
        special_token = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]

        for token in special_token:
            self.word_to_id[token] = self.vocab_size
            self.id_to_word[self.vocab_size] = token
            self.vocab_size += 1

        unique = set()
        for text in texts:
            words = text.lower().split()
            for word in words:
                unique.add(word)

        unique = sorted(list(unique))

        for text in unique:
            if text not in self.word_to_id:
                self.word_to_id[text] = self.vocab_size
                self.id_to_word[self.vocab_size] = text
                self.vocab_size += 1

        pass
    
    def encode(self, text: str) -> List[int]:
        """
        Convert text to list of token IDs.
        Use UNK for unknown words.
        """
        # YOUR CODE HERE
        number_list = []
        words = text.lower().split()

        for word in words:
            if word in self.word_to_id:
                number = self.word_to_id[word]
            else:
                number = self.word_to_id[self.unk_token]
            number_list.append(number)

        return number_list
    
    def decode(self, ids: List[int]) -> str:
        """
        Convert list of token IDs back to text.
        """
        # YOUR CODE HERE
        word_list = []

        for number in ids:
            if number in self.id_to_word:
                word_list.append(self.id_to_word[number])
            else:
                word_list.append(self.unk_token)
        return " ".join(word_list)
