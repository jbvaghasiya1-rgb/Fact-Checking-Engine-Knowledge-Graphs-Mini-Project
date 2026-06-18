"""
Fact Checking Engine - Foundation of Knowledge Graphs Mini-Project
==================================================================
Strategy: For each fact (subject, predicate, object), we query DBpedia via SPARQL
to check whether the triple exists or a related value can be found.
We assign a truth score between 0.0 and 1.0 based on the query result.

Truth score logic:
  - 1.0 : The exact triple (subject, predicate, object) exists in DBpedia
  - 0.8 : The subject exists with that predicate, but pointing to a DIFFERENT object
  - 0.5 : Subject exists in DBpedia but we cannot find any value for that predicate
  - 0.1 : Subject does not exist in DBpedia at all
  - 0.5 : DBpedia query failed / timeout (neutral fallback)
"""

import re
import time
import urllib.request
import urllib.parse
import urllib.error
import json
import sys
import os


DBPEDIA_SPARQL = "https://dbpedia.org/sparql"
DELAY_BETWEEN_QUERIES = 0.3
TIMEOUT = 10
MAX_RETRIES = 2


# STEP 1: PARSE THE INPUT FILES

def parse_nt_file(filepath, has_truth_value=True):
    """
    Parses an N-Triples file containing RDF reified statements.

    Each fact in the train file has 5 lines:
      1. <fact_uri> rdf:type rdf:Statement
      2. <fact_uri> hasTruthValue "X"
      3. <fact_uri> rdf:subject <subject_uri>
      4. <fact_uri> rdf:predicate <predicate_uri>
      5. <fact_uri> rdf:object <object_uri>

    Test file has 4 lines (no truth value line).

    Returns: list of dicts with keys: uri, subject, predicate, object, truth_value (optional)
    """
    facts = {}

    uri_pattern = re.compile(r'<([^>]+)>')
    literal_pattern = re.compile(r'"([^"]+)"')

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            uris = uri_pattern.findall(line)
            if len(uris) < 2:
                continue

            fact_uri = uris[0]
            predicate_uri = uris[1]

            if fact_uri not in facts:
                facts[fact_uri] = {'uri': fact_uri}

            # Identify what kind of line this is
            if 'rdf-syntax-ns#subject' in predicate_uri:
                facts[fact_uri]['subject'] = uris[2] if len(uris) > 2 else None

            elif 'rdf-syntax-ns#predicate' in predicate_uri:
                facts[fact_uri]['predicate'] = uris[2] if len(
                    uris) > 2 else None

            elif 'rdf-syntax-ns#object' in predicate_uri:
                facts[fact_uri]['object'] = uris[2] if len(uris) > 2 else None

            elif 'hasTruthValue' in predicate_uri:
                lit = literal_pattern.search(line)
                if lit:
                    facts[fact_uri]['truth_value'] = float(lit.group(1))

    # Filter to only complete facts (must have subject, predicate, object)
    complete = []
    for uri, data in facts.items():
        if 'subject' in data and 'predicate' in data and 'object' in data:
            complete.append(data)

    print(f"  Parsed {len(complete)} facts from {os.path.basename(filepath)}")
    return complete


# STEP 2: QUERY DBPEDIA VIA SPARQL

def sparql_query(query):
    """
    Sends a SPARQL SELECT query to DBpedia and returns the JSON result.
    Returns None on failure.
    """
    params = urllib.parse.urlencode({
        'query': query,
        'format': 'application/sparql-results+json'
    })
    url = f"{DBPEDIA_SPARQL}?{params}"

    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    'Accept': 'application/sparql-results+json',
                    'User-Agent': 'FactChecker/1.0 (KG Mini-Project)'
                }
            )
            with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
                return json.loads(response.read().decode('utf-8'))
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(1)
            else:
                return None


def check_fact_in_dbpedia(subject_uri, predicate_uri, object_uri):
    """
    Checks a single (subject, predicate, object) triple against DBpedia.
    Returns a truth score float between 0.0 and 1.0.

    Logic:
      - ASK query: does exact triple exist?  → 1.0
      - SELECT query: what object(s) does subject have for predicate?
          - If we get results but object doesn't match → 0.8 (subject+predicate valid, wrong object)
          - If no results at all → 0.1 (subject likely doesn't exist or predicate inapplicable)
      - On error/timeout → 0.5 (neutral)
    """

    # Query 1: Does the exact triple exist?
    ask_query = f"""
    ASK {{
        <{subject_uri}> <{predicate_uri}> <{object_uri}> .
    }}
    """
    result = sparql_query(ask_query)

    if result is not None:
        if result.get('boolean') == True:
            return 1.0  # Exact match found → TRUE

        # Query 2: Does subject have ANY value for this predicate?
        select_query = f"""
        SELECT ?obj WHERE {{
            <{subject_uri}> <{predicate_uri}> ?obj .
        }} LIMIT 5
        """
        result2 = sparql_query(select_query)

        if result2 is not None:
            bindings = result2.get('results', {}).get('bindings', [])
            if len(bindings) > 0:
                # Subject has this predicate but pointing to something else → likely FALSE
                return 0.8
            else:
                # Subject exists but no value for this predicate → uncertain/false
                return 0.1
        else:
            return 0.5  # Query 2 failed

    else:
        return 0.5  # Query 1 failed (timeout/network)


# STEP 3: GENERATE RESULT FILE

def generate_result_file(facts, output_path):
    """
    Writes the result.ttl file in the required format:
      <Fact-URI> <http://swc2017.aksw.org/hasTruthValue> "0.95"^^<http://www.w3.org/2001/XMLSchema#double> .
    """
    TRUTH_VALUE_PROP = "http://swc2017.aksw.org/hasTruthValue"
    XSD_DOUBLE = "http://www.w3.org/2001/XMLSchema#double"

    with open(output_path, 'w', encoding='utf-8') as f:
        for fact in facts:
            uri = fact['uri']
            score = fact['predicted_score']
            line = f'<{uri}> <{TRUTH_VALUE_PROP}> "{score:.4f}"^^<{XSD_DOUBLE}> .\n'
            f.write(line)

    print(f"\n✅ Result file written to: {output_path}")
    print(f"   Total facts: {len(facts)}")


# STEP 4: EVALUATE ON TRAINING DATA

def evaluate_on_train(facts):
    """
    Prints a simple accuracy report on training data.
    Useful for prechecking.
    """
    correct = 0
    total = 0
    for f in facts:
        if 'truth_value' in f and 'predicted_score' in f:
            truth = f['truth_value']
            pred = f['predicted_score']
            # Simple threshold at 0.5
            pred_label = 1.0 if pred >= 0.5 else 0.0
            if pred_label == truth:
                correct += 1
            total += 1

    if total > 0:
        print(
            f"\n Training Accuracy: {correct}/{total} = {correct/total*100:.1f}%")

# MAIN EXECUTION


def run(input_file, output_file, has_truth_value, max_facts=None):
    print(f"\n{'='*60}")
    print(f"  Fact Checker - Knowledge Graph Mini-Project")
    print(f"{'='*60}")
    print(f"\n Input:  {input_file}")
    print(f" Output: {output_file}")

    # Step 1: Parse
    print(f"\n[1/3] Parsing input file...")
    facts = parse_nt_file(input_file, has_truth_value)

    # Optional: limit for testing
    if max_facts:
        facts = facts[:max_facts]
        print(f"  (Limited to first {max_facts} facts for testing)")

    # Step 2: Check each fact
    print(f"\n[2/3] Querying DBpedia for {len(facts)} facts...")
    print(
        f"  (This will take ~{len(facts) * DELAY_BETWEEN_QUERIES:.0f}s due to rate limiting)\n")

    for i, fact in enumerate(facts):
        subject = fact.get('subject', '')
        predicate = fact.get('predicate', '')
        obj = fact.get('object', '')

        score = check_fact_in_dbpedia(subject, predicate, obj)
        fact['predicted_score'] = score

        # Progress indicator
        truth_str = f" | truth={fact['truth_value']}" if 'truth_value' in fact else ""
        status = "✓" if score >= 0.9 else ("?" if score >= 0.5 else "✗")
        subj_short = subject.split('/')[-1][:30]
        pred_short = predicate.split('/')[-1]
        obj_short = obj.split('/')[-1][:25]
        print(f"  [{i+1:4d}/{len(facts)}] {status} score={score:.2f}{truth_str}")
        print(f"           {subj_short} → {pred_short} → {obj_short}")

        time.sleep(DELAY_BETWEEN_QUERIES)

    # Step 3: Generate output
    print(f"\n[3/3] Writing result file...")
    generate_result_file(facts, output_file)

    # Optional evaluation on train
    if has_truth_value:
        evaluate_on_train(facts)

    return facts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description='Fact Checker for Knowledge Graph Mini-Project'
    )
    parser.add_argument('--input', required=True,
                        help='Path to input NT file (train or test)')
    parser.add_argument('--output', default='result.ttl',
                        help='Path to output TTL file (default: result.ttl)')
    parser.add_argument('--train', action='store_true',
                        help='Set this flag if input is the training file (has truth values)')
    parser.add_argument('--max', type=int, default=None,
                        help='Limit to N facts (for quick testing)')

    args = parser.parse_args()

    run(
        input_file=args.input,
        output_file=args.output,
        has_truth_value=args.train,
        max_facts=args.max
    )
