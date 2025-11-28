import json
import click
import dspy
dspy.configure(lm=dspy.LM('ollama/phi3.5:3.8b-mini-instruct-q4_K_M'))
from agent.graph_hybrid import RetailAnalyticsGraph

@click.command()
@click.option('--batch', required=True, help='Path to input questions JSONL file')
@click.option('--out', required=True, help='Path to output results JSONL file')
def main(batch, out):
    agent = RetailAnalyticsGraph()
    results = []
    with open(batch, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            question = item['question']
            format_hint = item['format_hint']
            qid = item['id']
            output = agent.run(question, format_hint)
            output['id'] = qid
            results.append(output)
    with open(out, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

if __name__ == '__main__':
    main()
