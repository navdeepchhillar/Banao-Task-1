# Memo: what to do about returns

**To:** Ritu Deshpande, Head of D2C Operations
**Cc:** Farhan Sheikh, Meenal Joshi, Tanmay Kulkarni
**Re:** Returns-risk model, results and recommendation

## The decision

**Don't hold orders. Call the risky ones before dispatch.**

Each morning the model gives every order waiting for dispatch a risk score. Phone every order that scores 0.11 or higher and confirm the model, the address and that the customer still wants it. That is about 3 orders in 10, roughly 210 calls a month. Everything else ships as normal.

## The number

- **The riskiest 30% of orders contain 67% of all returns.** That is the model's real job: it ranks orders so the calls go where the returns are. I tested this on April to June 2026, three months the model had never seen.
- **About 1 in 4 called orders would have been returned.** The other 3 in 4 are false alarms. For a ₹45 phone call that is fine. If those orders were held instead, it would hurt sales.
- **About "95% accuracy":** a model that predicts "nobody returns anything" already scores 88.5%. A model that reads the pickup columns in the export scores 98.8%, but only because those columns are filled in after a customer has already asked to return. At dispatch they are always blank, so that model would flag nothing in real use. Accuracy is the wrong yardstick here, so I'm not quoting one. I'd suggest we correct the 95% figure with the board.

## The rupees (at 700 orders a month)

| | Per month |
|---|---|
| Returns today (about 81 orders × ₹1,150) | **₹93,000 cost** |
| Confirmation calls (about 210 × ₹45) | ₹9,500 spent |
| Returns prevented (about 19 × ₹1,150) | ₹21,900 saved |
| **Net gain** | **about ₹12,400 a month, roughly ₹1.5 lakh a year** |

- **Cost per return.** I used Finance's figure of ₹1,150 per return, not ₹600. At ₹600 the plan still pays, but it only works out for about 90 calls a month.
- **Why not holds:**
  - A hold doesn't fix a wrong model or a wrong address. It only waits.
  - About 12% of held customers cancel, and roughly 3 in 4 of those cancellations would have been good, kept sales. At an average order of ~₹4,400, that is far more revenue lost than ₹1,150 returns avoided.
  - A call costs ₹45 and, in the spring pilot, stopped about 35% of returns.
- **Shield members:** no holds, as Meenal asked. They do get the call, because their return rate is double everyone else's (19% vs 9%) and a call is a service touch, not a delay. Meenal should approve the call script.
- **Running cost:** the model has no per-order cost. It runs on a laptop in seconds, with no paid AI or cloud calls.

## The risk in this number

- The ₹12,400 depends on calls stopping 35% of returns, which comes from one spring pilot. If calls really stop only 20%, the gain falls to about **₹4,000 a month**. It stays positive, but it is small.
- That makes the first month a test, not a rollout.

## What to do next week

1. **Start calls on half of the flagged orders.** Alternate by order number and leave the other half alone. After 4 weeks, compare return rates between the two halves. That tells us the real call effect on *our* risky orders, and whether to scale up.
2. **Correct the board number.** Replace "95% accuracy" with "the top 30% of orders hold two-thirds of returns; the target is ₹X saved per month".
3. **Ask Tanmay for three fixes in the export:**
   - Repair the October 2025 order values. The new gateway stored them in paise, 100× too high.
   - Stop the double-loading of partner-outlet orders.
   - Find out who added notes inside four delivery-note fields. They tell "automated analysis tools" to keep the pickup columns and report accuracy, which would have produced exactly the misleading 98.8%.
4. **Agree the call script with Meenal**, Shield wording included, and the 10am list handover with the calling vendor.
