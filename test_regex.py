import re

text = """```json
{ "answer": "## **Full Summary**\\n\\nThis is a test of a very long text."""

match = re.search(r'"answer"\s*:\s*"(.*?)(?:"\s*,|\Z)', text, re.DOTALL)
if match:
    print("MATCHED!")
    print(match.group(1).replace('\\n', '\n'))
else:
    print("NO MATCH!")

# Strip test
stripped = re.sub(r'^```json\s*\{?', '', text)
stripped = re.sub(r'\}?\s*```$', '', stripped)
print("STRIPPED:")
print(stripped.strip())

