"""
digital_empathy.py
A compact pipeline to estimate "Digital Empathy" (EI) per user from Twitter data.

Usage:
  1) Use Twitter API: set TWITTER_BEARER_TOKEN and run collect_tweets(...) OR
  2) Use an existing CSV (columns: tweet_id, user_id, text, created_at, in_reply_to_user_id, referenced_user_ids)
  3) Run: python digital_empathy.py --input tweets.csv --out results.csv

Notes:
 - This is an educational / research prototype. Respect Twitter terms, privacy, and ethics.
 - For empathy detection we use a Hugging Face model; change MODEL_NAME if you prefer another.
"""

import os
import argparse
import json
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from tqdm import tqdm

# NLP & modeling
import spacy
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch

# Twitter (optional)
import tweepy

# ---------------------------
# Configuration / constants
# ---------------------------
MODEL_NAME = "samrawal/empathy-distilbert"  # replace if you want another HF model
SPACY_MODEL = "en_core_web_sm"

# Weights used to combine components (tweak as needed)
ALPHA_TEXT = [0.5, 0.3, 0.2]  # [EP, sentiment, LSF] weights
BETA_NET = [0.4, 0.4, 0.2]    # [reciprocity, clustering, degree]
GAMMA = [0.6, 0.4]            # [text_component, network_component]


# ---------------------------
# Utilities
# ---------------------------
def collect_tweets_twitter_api(query: str, max_results: int = 1000, bearer_token: Optional[str] = None) -> pd.DataFrame:
    """
    Collect tweets matching query via Twitter API v2 (recent search).
    Returns a DataFrame with columns: tweet_id, user_id, text, created_at, in_reply_to_user_id, referenced_user_ids
    NOTE: requires Twitter Academic API access for large volumes.
    """
    if bearer_token is None:
        raise ValueError("Twitter bearer token not provided. Set bearer_token param or use CSV input.")

    client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=True)

    tweets_out = []
    # pagination
    paginator = tweepy.Paginator(
        client.search_recent_tweets,
        query=query,
        tweet_fields=["author_id", "created_at", "public_metrics", "entities", "in_reply_to_user_id", "referenced_tweets"],
        expansions=None,
        max_results=100  # per request
    )

    count = 0
    for page in paginator:
        if page.data is None:
            continue
        for t in page.data:
            referenced = []
            if hasattr(t, "referenced_tweets") and t.referenced_tweets is not None:
                # We store referenced tweet ids as JSON string or list
                for ref in t.referenced_tweets:
                    referenced.append(ref.get("id"))
            tweets_out.append({
                "tweet_id": t.id,
                "user_id": t.author_id,
                "text": t.text,
                "created_at": t.created_at,
                "in_reply_to_user_id": getattr(t, "in_reply_to_user_id", None),
                "referenced_tweet_ids": referenced
            })
            count += 1
            if count >= max_results:
                break
        if count >= max_results:
            break

    df = pd.DataFrame(tweets_out)
    return df


def load_data_from_csv(path: str) -> pd.DataFrame:
    """Load prepared CSV containing tweet fields."""
    df = pd.read_csv(path)
    # Ensure consistent column names
    expected = ["tweet_id", "user_id", "text", "created_at"]
    for c in expected:
        if c not in df.columns:
            raise ValueError(f"CSV missing required column: {c}")
    # create missing optional columns
    if "in_reply_to_user_id" not in df.columns:
        df["in_reply_to_user_id"] = np.nan
    if "referenced_tweet_ids" not in df.columns:
        df["referenced_tweet_ids"] = np.nan
    return df


# ---------------------------
# Preprocessing
# ---------------------------
def init_spacy():
    try:
        nlp = spacy.load(SPACY_MODEL)
    except Exception as e:
        print("spaCy model not found. Run: python -m spacy download en_core_web_sm")
        raise e
    return nlp

def clean_text_spacy(nlp, text: str) -> str:
    """
    Basic cleaning: lowercasing, remove URLs/mentions (we expect text to be raw),
    tokenization + lemmatization, remove stop words and non-alpha tokens.
    """
    if not isinstance(text, str):
        return ""
    # simple removals
    text = text.replace("\n", " ").strip()
    doc = nlp(text)
    tokens = []
    for token in doc:
        if token.is_stop or not token.is_alpha:
            continue
        tokens.append(token.lemma_.lower())
    return " ".join(tokens)


# ---------------------------
# Empathy & sentiment scoring
# ---------------------------
class EmpathyScorer:
    def __init__(self, model_name: str = MODEL_NAME, device: Optional[int] = None):
        """
        Loads a HF model for empathy classification.
        model_name: name of HF model or local path
        device: torch device id (0,1,...) or -1 for CPU. If None, automatically choose.
        """
        # choose device
        if device is None:
            device = 0 if torch.cuda.is_available() else -1
        self.device = device
        print(f"[EmpathyScorer] loading model {model_name} on device {self.device} ...")
        # Use pipeline for convenience
        self.pipe = pipeline("text-classification", model=model_name, tokenizer=model_name, return_all_scores=True, device=self.device)
        # For sentiment, we use a lightweight approach (can substitute VADER if desired)
        # We'll use the same pipeline if model supports multi-class; here we'll do a quick polarity estimation using model logits if available.
        # If you prefer, integrate VADER:
        try:
            from nltk.sentiment import SentimentIntensityAnalyzer
            self._sia = SentimentIntensityAnalyzer()
        except Exception:
            self._sia = None

    def empathy_probability(self, text: str) -> float:
        """
        Returns empathy class probability (0..1). Pipeline returns list of dicts per label.
        We attempt to find a label called 'empathy' or choose the second class probability if binary.
        """
        if not text:
            return 0.0
        out = self.pipe(text[:512])  # limit input length
        # out example: [[{'label':'NEG', 'score':0.1}, {'label':'POS', 'score':0.9}]]
        # or [{'label': 'LABEL_0', 'score':...}, ...]
        # We'll try heuristics:
        scores = out[0]
        # Try to find label names containing 'empath' or 'empathy' or 'support'
        for choice in scores:
            lab = choice["label"].lower()
            if "empath" in lab or "empathetic" in lab or "empathy" in lab or "support" in lab:
                return float(choice["score"])
        # fallback: if binary, return probability of class index 1
        if len(scores) == 2:
            # choose the one with higher index as 'empathy' heuristic
            return float(scores[1]["score"])
        # else return highest-scoring label's score
        best = max(scores, key=lambda x: x["score"])
        return float(best["score"])

    def sentiment_valence(self, text: str) -> float:
        """
        Return sentiment polarity [-1,1]. Uses NLTK's SIA if available, otherwise a simple heuristic.
        """
        if not text:
            return 0.0
        if self._sia:
            v = self._sia.polarity_scores(text)
            return float(v["compound"])  # range -1..1
        # fallback: simple heuristic: positive words minus negative words (very rough)
        # (In practice, install NLTK VADER or use a pretrained sentiment model)
        return 0.0


# ---------------------------
# Network construction
# ---------------------------
def build_interaction_graph(df: pd.DataFrame) -> nx.DiGraph:
    """
    Build directed weighted graph from tweet reply/mention metadata.
    Requires 'user_id' and 'in_reply_to_user_id' columns; 'referenced_tweet_ids' optional.
    If no reply info available, will approximate by adding edges from chronological co-occurrence (optional).
    """
    G = nx.DiGraph()
    users = df['user_id'].unique().tolist()
    G.add_nodes_from(users)

    # add edges for replies
    for _, row in df.iterrows():
        u = row['user_id']
        v = row.get('in_reply_to_user_id', None)
        if pd.notna(v) and v != "" and not np.isnan(v):
            try:
                v = int(v)
            except:
                pass
            if u != v:
                if G.has_edge(u, v):
                    G[u][v]['weight'] += 1
                else:
                    G.add_edge(u, v, weight=1)
    # Optionally add mention edges if entities/mentions are present (not implemented generically)
    # For demonstration, if no edges built, create a weak interaction graph based on co-occurrence within time windows
    if G.number_of_edges() == 0:
        print("[build_interaction_graph] No reply edges found — creating approximate edges using temporal co-occurrence.")
        # naive: for tweets in same minute, connect users (small weight)
        df_sorted = df.sort_values('created_at')
        # group by minute
        df_sorted['minute'] = pd.to_datetime(df_sorted['created_at']).dt.floor('min')
        groups = df_sorted.groupby('minute')
        for _, g in groups:
            users_min = g['user_id'].unique().tolist()
            for i in range(len(users_min)):
                for j in range(i+1, len(users_min)):
                    a, b = users_min[i], users_min[j]
                    if G.has_edge(a, b):
                        G[a][b]['weight'] += 1
                    else:
                        G.add_edge(a, b, weight=1)
                    if G.has_edge(b, a):
                        G[b][a]['weight'] += 1
                    else:
                        G.add_edge(b, a, weight=1)
    return G


# ---------------------------
# Metrics & Empathy Index
# ---------------------------
def compute_network_features(G: nx.DiGraph) -> Dict[Any, Dict[str, float]]:
    """
    Compute reciprocity, clustering coefficient, and weighted degree centrality per node.
    Returns dict: {node: {'reciprocity':..., 'clustering':..., 'degree':...}}
    """
    # Reciprocity: network-level metric exists; per-node reciprocity computed as ratio of reciprocated edges
    # We'll compute a simple per-node reciprocity: number of mutual neighbors / out-degree
    features = {}
    undirected = G.to_undirected()

    # clustering (for undirected)
    clustering = nx.clustering(undirected, weight='weight')
    # degree centrality (weighted) - NetworkX degree_centrality ignores weights; compute normalized weighted degree
    degree = {}
    max_deg = 0.0
    for n in G.nodes():
        wdeg = sum((d.get('weight', 1) for _, _, d in G.out_edges(n, data=True)))
        degree[n] = wdeg
        if wdeg > max_deg:
            max_deg = wdeg
    # normalize degree
    for n in degree:
        degree[n] = degree[n] / (max_deg + 1e-9)

    # reciprocity per node
    for n in G.nodes():
        out_neighbors = set(G.successors(n))
        in_neighbors = set(G.predecessors(n))
        if len(out_neighbors) == 0:
            rec = 0.0
        else:
            rec = len(out_neighbors & in_neighbors) / max(1, len(out_neighbors))
        features[n] = {
            'reciprocity': rec,
            'clustering': float(clustering.get(n, 0.0)),
            'degree': float(degree.get(n, 0.0))
        }
    return features


def compute_text_features(df: pd.DataFrame, scorer: EmpathyScorer, nlp) -> pd.DataFrame:
    """
    Compute per-user aggregated text features:
     - empathy_prob: mean empathy probability over user's tweets
     - sentiment: mean sentiment valence
     - lsf: linguistic style feature (count of supportive lemmas / tweet length normalized)
    Returns aggregated DataFrame indexed by user_id with columns ['E_text_EP', 'E_text_SP', 'E_text_LSF'].
    """
    # Preprocess and score tweets
    texts = df['text'].fillna("").astype(str).tolist()
    clean_texts = [clean_text_spacy(nlp, t) for t in tqdm(texts, desc="Cleaning texts")]
    df['clean_text'] = clean_texts

    empathy_scores = []
    sentiments = []
    lsf_scores = []
    for t in tqdm(df['clean_text'].tolist(), desc="Scoring empathy & sentiment"):
        ep = scorer.empathy_probability(t)
        sv = scorer.sentiment_valence(t)
        # LSF: a simple supportive-word count heuristic (you can expand with lexicons)
        supportive_words = set(["understand", "feel", "sorry", "support", "care", "there", "listen", "help", "sending", "love"])
        lsf = sum(1 for tok in t.split() if tok in supportive_words)
        lsf_norm = lsf / max(1, len(t.split()))
        empathy_scores.append(ep)
        sentiments.append(sv)
        lsf_scores.append(lsf_norm)
    df['ep'] = empathy_scores
    df['sv'] = sentiments
    df['lsf'] = lsf_scores

    # aggregate per user
    agg = df.groupby('user_id').agg({
        'ep': 'mean',
        'sv': 'mean',
        'lsf': 'mean'
    }).rename(columns={'ep': 'E_text_EP', 'sv': 'E_text_SP', 'lsf': 'E_text_LSF'})

    return agg


def compute_empahy_index_per_user(text_feats: pd.DataFrame, net_feats: Dict[Any, Dict[str, float]]) -> pd.DataFrame:
    """
    Combine text and network features into final Empathy Index (EI) per user.
    text_feats: DataFrame indexed by user_id with E_text_EP, E_text_SP, E_text_LSF
    net_feats: dict per node with reciprocity/clustering/degree
    """
    users = set(text_feats.index.tolist()) | set(net_feats.keys())
    rows = []
    for u in users:
        t = text_feats.loc[u] if u in text_feats.index else pd.Series({'E_text_EP':0.0,'E_text_SP':0.0,'E_text_LSF':0.0})
        # text component
        e_text = ALPHA_TEXT[0]*float(t['E_text_EP']) + ALPHA_TEXT[1]*((t['E_text_SP']+1.0)/2.0) + ALPHA_TEXT[2]*float(t['E_text_LSF'])
        # network component
        nf = net_feats.get(u, {'reciprocity':0.0,'clustering':0.0,'degree':0.0})
        e_net = BETA_NET[0]*nf['reciprocity'] + BETA_NET[1]*nf['clustering'] + BETA_NET[2]*nf['degree']
        ei = GAMMA[0]*e_text + GAMMA[1]*e_net
        rows.append({
            'user_id': u,
            'E_text': e_text,
            'E_net': e_net,
            'EI': ei,
            'reciprocity': nf['reciprocity'],
            'clustering': nf['clustering'],
            'degree': nf['degree'],
            'E_text_EP': t['E_text_EP'],
            'E_text_SP': t['E_text_SP'],
            'E_text_LSF': t['E_text_LSF']
        })
    out_df = pd.DataFrame(rows).set_index('user_id')
    return out_df


# ---------------------------
# Visualization / helpers
# ---------------------------
def plot_ei_hist(EI_scores: pd.Series, out_path: Optional[str] = None):
    plt.figure(figsize=(6,4))
    plt.hist(EI_scores.dropna(), bins=25, edgecolor='k')
    plt.title("Empathy Index (EI) distribution")
    plt.xlabel("EI")
    plt.ylabel("Users")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
    else:
        plt.show()


# ---------------------------
# Main pipeline
# ---------------------------
def run_pipeline(input_csv: Optional[str] = None,
                 collect_query: Optional[str] = None,
                 twitter_bearer: Optional[str] = None,
                 max_tweets: int = 1000,
                 output_csv: str = "empathy_results.csv"):
    # 1) Load data
    if input_csv:
        print(f"[run_pipeline] Loading CSV: {input_csv}")
        df = load_data_from_csv(input_csv)
    elif collect_query:
        print(f"[run_pipeline] Collecting tweets for query: {collect_query}")
        df = collect_tweets_twitter_api(query=collect_query, max_results=max_tweets, bearer_token=twitter_bearer)
    else:
        raise ValueError("Either input_csv or collect_query must be provided.")

    # 2) init NLP & scorer
    nlp = init_spacy()
    scorer = EmpathyScorer(model_name=MODEL_NAME)

    # 3) compute text features
    text_feats = compute_text_features(df, scorer, nlp)

    # 4) build graph & compute network features
    G = build_interaction_graph(df)
    net_feats = compute_network_features(G)

    # 5) compute EI
    results = compute_empahy_index_per_user(text_feats, net_feats)

    # 6) output & visualize
    results.to_csv(output_csv)
    print(f"[run_pipeline] Results saved to {output_csv}. Top users by EI:")
    print(results.sort_values('EI', ascending=False).head(10))
    plot_ei_hist(results['EI'])

    return results, G


# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Digital Empathy pipeline")
    parser.add_argument("--input", type=str, help="Path to tweets CSV (if provided).")
    parser.add_argument("--query", type=str, help="Twitter query for recent search (e.g., '#BeKind OR #YouAreNotAlone').")
    parser.add_argument("--bearer", type=str, help="Twitter bearer token (or set TWITTER_BEARER_TOKEN env var).")
    parser.add_argument("--max", type=int, default=1000, help="Max tweets to collect if using API.")
    parser.add_argument("--out", type=str, default="empathy_results.csv", help="CSV output path.")
    args = parser.parse_args()

    bearer = args.bearer or os.environ.get("TWITTER_BEARER_TOKEN", None)
    run_pipeline(input_csv=args.input, collect_query=args.query, twitter_bearer=bearer, max_tweets=args.max, output_csv=args.out)
