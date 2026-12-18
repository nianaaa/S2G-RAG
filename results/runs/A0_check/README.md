We checked why our correct retrieval is 61.2% while the paper reports 52.7%.
We compared the gold and retrieved titles of 10 questions by hand and all 10 were right.
A recount of all 1000 questions also gives 612.
We found no bug in the metric. The likely reason is that the released judge was retrained, but this is not proven.
B200 run 60.6%, Kaggle 61.2%: hardware is ruled out.
z ≈ 5.4 against the paper's 52.7%: the gap is real, not luck.
Hadi's reply: use Task 1 as the baseline.