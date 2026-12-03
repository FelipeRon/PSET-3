import os
import pandas as pd
import snowflake.connector
from src.datos import DOCS, TABLE, canonical_hash, dump, snapshot, validate
_, saved = snapshot()
fields = ('ACCOUNT','USER','ROLE','WAREHOUSE','DATABASE','PRIVATE_KEY_FILE')
with snowflake.connector.connect(**{f.lower():os.environ['SNOWFLAKE_'+f] for f in fields}) as connection:
    cur = connection.cursor().execute('SELECT * FROM '+TABLE)
    read = validate(pd.DataFrame(cur.fetchall(), columns=[col[0] for col in cur.description]))
    query_id = cur.sfqid
digest = canonical_hash(read)
value = {'table':TABLE,'query_id':query_id,'rows':len(read),'sha256':digest,
         'matches_snapshot':digest==saved['dataset_sha256']}
dump(DOCS/'evidencias'/'snowflake_reconsulta.json',value)
print(value)
