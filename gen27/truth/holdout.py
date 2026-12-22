"""Eight prompts for the published score. Settings are tuned on ../prompts.py only and never on these."""
TABLE = ('Station,Platform,Departure,Delay\nNorthgate,2,08:15,0\nMill Road,5,08:22,4\nHarbour,1,08:40,12\n'
         'Old Town,3,08:55,0\nAirport,6,09:05,7\nLakeside,2,09:20,0\n')
CODE = '''function groupBy(items, key) {
  const out = {};
  for (let i = 0; i < items.length; i++) {
    const k = items[i][key];
    if (!out[k]) out[k] = [];
    out[k].push(items[i]);
  }
  return out;
}
'''
MAIL = ('Hi team, the delivery of the new chairs moved from Tuesday 4 March to Friday 7 March because the supplier lost a '
        'truck. Please clear the second floor by Thursday evening. Anna has the keys. Budget is unchanged at 8,400 euros. '
        'If you need a desk on Friday, book one on the first floor before noon on Wednesday.')
PROMPTS = {
    'dialogue': 'Write a short dialogue between a violin maker and a customer who wants to sell an old violin.',
    'science': 'Why does the Moon always show the same face to the Earth? Explain it to a twelve-year-old.',
    'code_new': 'Write a Python function that merges overlapping integer intervals, with a docstring and a usage example.',
    'plan': 'I have two hours and 30 euros. Suggest a dinner for six people with a shopping list.',
    'convert': 'Turn this table into a JSON array of objects.\n\n' + TABLE,
    'refactor': 'Rewrite this function in modern JavaScript and add a JSDoc comment.\n\n' + CODE,
    'reply': 'Write a polite reply to this mail that confirms every date.\n\n' + MAIL,
    'question': 'Answer in full sentences: who has the keys, what is the budget and when do the chairs arrive?\n\n' + MAIL,
}
