-- Geographic risk: states with at least 1,000 loans, riskiest first
SELECT
    state,
    count(*)                                                       AS loans,
    round(avg(defaulted) * 100, 2)                                 AS default_rate_pct,
    round(sum(chargeoff_amount) / sum(gross_approved) * 100, 2)    AS loss_rate_pct
FROM loans
GROUP BY state
HAVING count(*) >= 1000
ORDER BY default_rate_pct DESC;
