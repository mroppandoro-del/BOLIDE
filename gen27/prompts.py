"""Eight everyday chat tasks: four open-ended, four that work on supplied text. Fixed before any tuning."""
CODE = '''def load_orders(path):
    orders = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            order = {"id": int(parts[0]), "customer": parts[1], "total": float(parts[2])}
            orders.append(order)
    return orders

def total_by_customer(orders):
    totals = {}
    for order in orders:
        if order["customer"] not in totals:
            totals[order["customer"]] = 0
        totals[order["customer"]] += order["total"]
    return totals
'''
TEXT = ('The town library reopened on Monday after a two-year renovation. The building now has a larger reading room, '
        'twelve public computers and a small garden for events. Opening hours are 9 am to 7 pm on weekdays and 10 am to '
        '4 pm on Saturdays. The project cost 3.2 million euros, of which the region paid half. The director, Marta Ruiz, '
        'said that visitor numbers had been falling before the work began and that she hopes to welcome 400 people a day.')
PROMPTS = {
    'story': 'Write a short story about a lighthouse keeper who finds a message in a bottle.',
    'explain': 'Explain how a refrigerator keeps food cold, in simple terms.',
    'code': 'Write a Python function that checks whether a string is a valid IPv4 address, with a short docstring and three tests.',
    'advice': 'Give me a three-day study plan for a history exam on the French Revolution.',
    'edit_code': 'Add type hints to this code and handle blank lines in the file. Return the full code.\n\n' + CODE,
    'summary': 'Summarise this article in three bullet points.\n\n' + TEXT,
    'rewrite': 'Fix the tone of this article so it is friendlier, and keep every fact.\n\n' + TEXT,
    'extract': 'List every number in this article with what it refers to, as a JSON object.\n\n' + TEXT,
}
