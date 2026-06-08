# Smart Node Interview - Part 4

A. Chunking Algorithm

Write a function to:

* split text by semantic boundaries,
* maintain overlap,
* avoid breaking sentences.

B. Embeddings Pipeline

Write code to:

* batch documents
* generate embeddings
* index them in a vector DB
* handle failures

C. Retrieval Re-ranking
Implement a simple re-ranking using:

* cosine similarity
* metadata boost
* or LLM-based re-ranking

D. Build a Minimal RAG Function
Implement:

```python
def rag_answer(question, retriever, llm):
    # embed question
    # retrieve top chunks
    # construct prompt
    # call LLM
    # return answer
```

Please dont use AI here

<hr>
Write a Python function to count how many times each word appears in a text string.

Write a function that takes a list of numbers and returns only even numbers.

Given a JSON file, how would you load it and print specific fields?

<hr>

## A. Chunking
```python
!pip install -q semantic-chunker[all]
```

```python
from semantic_chunker import get_chunker

lain_text = """Smart Node is a Sudan Based software solutions company. Sudan is in Africa..."""

chunker = get_chunker(
    "gpt-3.5-turbo",
    chunking_type="text",
    max_tokens=10,
    trim=False,
    overlap=5,
)

chunks = chunker.chunks(plain_text)
chunks

```

```text
['Smart Node is a Sudan Based software solutions company.',
 'Based software solutions company. Sudan is in Africa...']
```

```python
chunker.chunk_indices(plain_text)
```

```text
[(0, 'Smart Node is a Sudan Based software solutions company.'),
 (22, 'Based software solutions company. Sudan is in Africa...')]
```

<hr>
## Embeddings Pipeline
<h4>Batch Documents</h4>
```python
!pip install -q langchain_community unstructured langchain_openai langchain_chroma langchain_huggingface langchain-text-splitters fastembed
```

```python
from langchain_community.document_loaders import DirectoryLoader

loader = DirectoryLoader('./sample_data', glob='*.md')
docs = loader.load()
print(len(docs))
```

```text
1
```

<h4>Chunking</h4>

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=200,
    length_function=len,
    add_start_index=True,
)
chunks = splitter.split_documents(docs)
print(len(chunks))
```

```text
2
```

#### Embeddings

```python
from langchain_community.embeddings import FastEmbedEmbeddings

embedding_function = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"  # Example model; can be changed
)
```

```text
/usr/local/lib/python3.12/dist-packages/huggingface_hub/utils/_auth.py:112: UserWarning: 
The secret `HF_TOKEN` does not exist in your Colab secrets.
To authenticate with the Hugging Face Hub, create a token in your settings tab (https://huggingface.co/settings/tokens), set it as secret in your Google Colab and restart your session.
You will be able to reuse this secret in all of your notebooks.
Please note that authentication is recommended but still optional to access public models or datasets.
  warnings.warn(
```

```text
Downloading (incomplete total...): 0.00B [00:00, ?B/s]
```

```text
Fetching 5 files:   0%|          | 0/5 [00:00<?, ?it/s]
```

```text
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

#### Vector DB

```python
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings

db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_function,
    persist_directory='chroma',
)
```

#### Retrieval Re-Ranking Using An LLm

```python
retriever = db.as_retriever(k=20)
```

```python
retriever.invoke("housing")
```

```text
[Document(id='08881ea7-14a5-42fe-bb71-7abb4e5e2333', metadata={'start_index': 0, 'source': 'sample_data/README.md'}, page_content='This directory includes a few sample datasets to get you started.\n\ncalifornia_housing_data*.csv is California housing data from the 1990 US Census; more information is available at: https://docs.google.com/document/d/e/2PACX-1vRhYtsvc5eOR2FWNCwaBiKL6suIOrxJig8LcSBbmCbyYsayia_DvPOOBlXZ4CAlQ5nlDD8kTaIDRwrN/pub\n\nmnist_*.csv is a small sample of the MNIST database, which is described at: http://yann.lecun.com/exdb/mnist/'),
 Document(id='eaaebf98-f029-4f47-bb0f-a8ae6e09a9af', metadata={'start_index': 311, 'source': 'sample_data/README.md'}, page_content="mnist_*.csv is a small sample of the MNIST database, which is described at: http://yann.lecun.com/exdb/mnist/\n\nanscombe.json contains a copy of Anscombe's quartet; it was originally described in\n\nAnscombe, F. J. (1973). 'Graphs in Statistical Analysis'. American Statistician. 27 (1): 17-21. JSTOR 2682899.\n\nand our copy was prepared by the vega_datasets library.")]
```

```python
# !l.pip install -q "flashrank==0.2.9" "langchain==0.3.7"
```

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank

compressor = FlashrankRerank()

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)

compression_retriever.invoke("some query")
```

```text
[Document(metadata={'id': 1, 'relevance_score': 0.00042923595, 'source': 'sample_data/README.md', 'start_index': 0}, page_content='This directory includes a few sample datasets to get you started.\n\ncalifornia_housing_data*.csv is California housing data from the 1990 US Census; more information is available at: https://docs.google.com/document/d/e/2PACX-1vRhYtsvc5eOR2FWNCwaBiKL6suIOrxJig8LcSBbmCbyYsayia_DvPOOBlXZ4CAlQ5nlDD8kTaIDRwrN/pub\n\nmnist_*.csv is a small sample of the MNIST database, which is described at: http://yann.lecun.com/exdb/mnist/'),
 Document(metadata={'id': 0, 'relevance_score': 0.00033237477, 'start_index': 311, 'source': 'sample_data/README.md'}, page_content="mnist_*.csv is a small sample of the MNIST database, which is described at: http://yann.lecun.com/exdb/mnist/\n\nanscombe.json contains a copy of Anscombe's quartet; it was originally described in\n\nAnscombe, F. J. (1973). 'Graphs in Statistical Analysis'. American Statistician. 27 (1): 17-21. JSTOR 2682899.\n\nand our copy was prepared by the vega_datasets library.")]
```

## Minimal RAG Function

```python
from langchain_openai import OpenAI  # Updated import
from langchain.chains import RetrievalQA
```

```python
llm = OpenAI(openai_api_key="openai_api_key")
```

```python
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever
)
```

Or by using huggingface

```python
import os
from getpass import getpass
HF_TOKEN = getpass()
os.environ["HF_TOKEN"] = HF_TOKEN
```

```python
from langchain_huggingface import HuggingFaceEndpoint
from langchain.chains import RetrievalQA

model_name = "meta-llama/Llama-3.1-8B"

llm = HuggingFaceEndpoint(
    repo_id=model_name,
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7,
    do_sample=True,
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever
)
```

```python
result = qa_chain.invoke({"query": "what year is this data?"})
```

```python
result
```

```text
{'query': 'what year is this data?',
 'result': ' This data was collected in 1990.\n'}
```

```python
def rag_answer(query):
    # Embed question
    question_embedding = embedding_function(query)
    # retrieve top chunks
    top_chunks = compression_retriever.invoke(query)
    # Construct prompt and call LLM
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever
    )
    # response
    response = qa_chain.invoke({"query": query})
    return response
```

## Write a Python function to count how many times each word appears in a text string.


```python
from collections import Counter

def count_words(text):
    split = text.split(" ")
    count = Counter(split)
    return count

count_words("how much is much")

```

```text
Counter({'how': 1, 'much': 2, 'is': 1})
```

## Write a function that takes a list of numbers and returns only even numbers.

```python
def only_even(numbers):
    result  = []
    for num in numbers:
        if num % 2 == 0:
            result.append(num)

    return result

only_even([0, 1, 2, 3, 4, 5])
```

```text
[0, 2, 4]
```

## Given a JSON file, how would you load it and print specific fields?

```python
# Using json built-in module
import json

doc = {'name': "Hassan", "city": "Omdurman", "children": None}
# create json object
json_doc = json.dumps(doc)
json_doc
```

```text
'{"name": "Hassan", "city": "Omdurman", "children": null}'
```

```python
# retrieve json object to a python dictionary
retrieved_doc = json.loads(json_doc)
retrieved_doc
```

```text
{'name': 'Hassan', 'city': 'Omdurman', 'children': None}
```
