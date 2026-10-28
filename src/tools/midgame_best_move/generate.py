"""Rebuild the benchmark and both reports from durable experiment records.

No engine is started here. Publication requires a decided value for every
test-case move. Only round-1 mismatches and the two named extra cases go to
round 2. A capped tree with a FINAL stage supplies its saved end value.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime
import argparse
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src/tools/selfplay_tree'))
from driver import (atomic_write_text,canonical,digest,json_lines,legal,read_json,
    stamp,transform_move,write_json,play)
DATA=ROOT/'reports/data_20261028_1'; W2=DATA/'w2'
OUTPUT=ROOT/'bin/problem/midgame_best_move'
EXTRA={'424c0bc1bc944de8':'b5','65042b5d45daf831':'h4'}
END_VALUE_FIELDS=('last_final_stage','last_final_stage_value','end_value',
    'engine_seconds','stage_end_differs')


def note(text):
    with (DATA/'progress.md').open('a',encoding='utf8') as stream:
        stream.write('\n- '+stamp()+': '+text+'\n')


def inputs():
    original={p['id']:p for p in read_json(DATA/'inputs.json')['positions']}
    all_positions=json_lines(ROOT/'bin/problem/eval_stick/eval_stick.jsonl')
    out=[]
    for p in all_positions:
        p=dict(p);p['group']='eight' if p['id'] in original else 'other54'
        if p['id'] in original:
            p.update(verification_moves=original[p['id']]['verification_moves'],
                verification_levels=original[p['id']]['verification_levels'],chosen=original[p['id']]['chosen'])
        else:
            levels={float(c['settings']['probability']) for c in p['candidates']}
            assert len(levels)==1,levels
            p.update(verification_moves=[c['move'] for c in p['candidates']],
                verification_levels=[{88:93,93:98,98:99}[levels.pop()]],chosen=[])
        assert p['empties']==p['board'].count('-')
        assert set(p['verification_moves'])<=set(legal(p['board'],p['turn']))
        out.append(p)
    assert len(out)==62 and sum(len(p['verification_moves']) for p in out if p['group']=='other54')==215
    return out


def record_key(board,turn,move):
    cb,ct,sym=canonical(board,turn)
    return cb+' '+ct+' '+transform_move(move,sym)


def refresh_history():
    """Incremental, read-only scan of recorded root solves dated 10-27 onward.

    Offsets advance only after a complete JSON line; a live append is retried.
    Exact solves qualify; depth-limited searches and multi-move roots do not.
    """
    index=read_json(W2/'history_index.json',{'offsets':{},'records':{}})
    if index.get('version')!=2:index={'version':2,'offsets':{},'records':{}}
    paths=[]
    for folder in (ROOT/'reports').glob('data_*'):
        if folder.name[5:13]<'20261027':continue
        for name in ('results.jsonl','searches.jsonl'):
            paths.extend(p for p in folder.rglob(name) if 'checks' not in p.parts)
    for path in sorted(set(paths)):
        label=str(path.relative_to(ROOT));offset=index['offsets'].get(label,0)
        if path.stat().st_size<offset:offset=0
        totals=index.setdefault('file_seconds',{}).setdefault(label,{})
        if offset==0:totals.clear()
        with path.open('rb') as stream:
            stream.seek(offset)
            while True:
                begin=stream.tell();raw=stream.readline()
                if not raw:break
                if not raw.endswith(b'\n'):stream.seek(begin);break
                try:r=json.loads(raw)
                except ValueError:stream.seek(begin);break
                if DATA in path.parents and r.get('scope')!='imported':
                    scope=str(r.get('scope','unknown'))
                    totals[scope]=totals.get(scope,0)+r.get('engine_seconds',0)
                if r.get('status')!='ok' or not r.get('board') or 'value' not in r:continue
                result=r.get('result',{});op=r.get('op',result.get('kind'))
                moves=r.get('allowed_moves')
                if r.get('move') and op=='root':move=r['move']
                elif op=='root' and moves and len(moves)==1:move=moves[0]
                elif op=='exact':move=None
                else:continue
                prob=r.get('probability') or r.get('mpc') or result.get('probability')
                depth=r.get('depth') or r.get('depth_reached') or result.get('depth')
                if op!='exact' and depth!=r['board'].count('-'):continue
                if not result.get('end',False):continue
                cb,ct,_=canonical(r['board'],r['turn'])
                key=record_key(r['board'],r['turn'],move) if move else cb+' '+ct+' *exact'
                identity=r.get('key') or hashlib.sha256(raw).hexdigest()
                normalized={
                    'value':r['value'],'probability':prob,'engine':r.get('engine'),
                    'depth':depth,'source':label,'search_key':identity,'started':r.get('started'),
                    'finished':r.get('finished',result.get('finished')),'engine_sha256':r.get('engine_sha256',result.get('engine_sha256')),
                    'nodes':r.get('nodes',result.get('nodes')),'seconds':r.get('engine_seconds',result.get('time_ms',0)/1000),
                    'exact':op=='exact'}
                index['records'].setdefault(key,{})[identity]=normalized
                if op=='exact':
                    selected=r.get('best_move',result.get('move'))
                    if selected in legal(r['board'],r['turn']):
                        chosen_key=record_key(r['board'],r['turn'],selected)
                        index['records'].setdefault(chosen_key,{})[identity]=normalized
            index['offsets'][label]=stream.tell()
    write_json(W2/'history_index.json',index)
    seconds=Counter()
    for values in index.get('file_seconds',{}).values():seconds.update(values)
    write_json(W2/'time_totals.json',{'at':stamp(),'engine_seconds':sum(seconds.values()),'seconds_by_scope':dict(seconds)})
    return index['records']


def prior_searches(p,move,history):
    cb,ct,_=canonical(*play(p['board'],p['turn'],move))
    child=[{**r,'value':-r['value'],'orientation':'negated exact value of child position'}
        for r in history.get(cb+' '+ct+' *exact',{}).values()]
    return list(history.get(record_key(p['board'],p['turn'],move),{}).values())+child


def position_state(p):
    state=read_json(W2/f'positions/{p["id"]}.json',{})
    if p['group']=='eight':first=read_json(DATA/f'round1/{p["id"]}.json',{})
    else:first=state.get('round1',{})
    return state,first


def tree_runs(p,state):
    rows=[]
    old=read_json(DATA/f'positions/{p["id"]}.done.json')
    if old:rows.append(old)
    for path in state.get('tree_runs',[]):
        row=read_json(ROOT/path)
        if row:rows.append(row)
    return rows


def case_rows(p,state,first):
    rows=[c for c in first.get('cases',[]) if c['move'] in p['verification_moves']]
    assert len({c['move'] for c in rows})==len(rows),p['id']
    return rows


def decision(p,case,history,runs):
    move=case['move']
    needs_tree=case['S1']!=case['V1'] or EXTRA.get(p['id'])==move
    if not needs_tree:
        return {'value':case['V1'],'method':'round1_agreement'}
    relevant=[r for r in runs if move in r.get('values',{}) or move in r.get('requested_moves',[])]
    if relevant:
        r=relevant[-1]
        if r['status']=='FINAL' and r.get('values',{}).get(move) is not None:
            return {'value':r['values'][move],'method':'round2_tree_FINAL','tree':r}
        stages=[s for s in r.get('stages',[]) if s['status']=='FINAL']
        if (r['status']=='UNFINISHED' and stages
                and r.get('cap_seconds') is not None
                and r['engine_seconds']>=r['cap_seconds']):
            last=max(stages,key=lambda s:s['stage'])
            # Completion-record values come from root_values() at shutdown.
            # Never substitute the stage snapshot or a live tree value.
            end=r.get('values',{}).get(move)
            if last['stage'] in (1,2,3) and end is not None:
                stage_value=last['values'][move]
                return {'value':end,'method':'round2_tree_end_value','tree':r,
                    'last_final_stage':{k:last[k] for k in ('stage','M','S')},
                    'last_final_stage_value':stage_value,'end_value':end,
                    'engine_seconds':r['engine_seconds'],
                    'stage_end_differs':stage_value!=end}
        return {'value':None,'method':'tree_UNFINISHED','tree':r}
    return {'value':None,'method':'tree_pending'}


def resolve(p,history):
    state,first=position_state(p);runs=tree_runs(p,state);cases=case_rows(p,state,first)
    decisions={c['move']:decision(p,c,history,runs) for c in cases}
    values={m:d['value'] for m,d in decisions.items()}
    missing=[]
    if not first.get('complete'):missing.append('テストケースの1回目の比較が未完了')
    for m in p['verification_moves']:
        if m not in decisions:missing.append(m+'の自己対戦と読み切りが未実施')
    for m,d in decisions.items():
        if d['value'] is None:missing.append(m+'の2回目の木が'+('上限時間で終了したが終了時の石差を採用する条件を満たさない' if d['method']=='tree_UNFINISHED' else '未完了'))
    complete=not missing
    best=max(values.values()) if complete else None
    return {'position':p,'state':state,'round1':first,'cases':cases,'decisions':decisions,'values':values,
        'score':best,'best_moves':sorted(m for m,v in values.items() if v==best) if complete else [],
        'missing':missing,'complete':complete,'tree_runs':runs}


def details(r,history,manifest):
    p=r['position'];first=r['round1'];checked=[]
    refs={c['move']:c for c in p['candidates']}
    for c in r['cases']:
        d=r['decisions'][c['move']]
        checked.append({'move':c['move'],'final_value':d['value'],'decided_by':d['method'],
            'V1':c['yomikiri'],'S1':first.get('games',{}).get(c['move']),
            'round1':c,'round2':d.get('tree'),
            **{k:d[k] for k in END_VALUE_FIELDS if k in d},
            'recorded_searches':prior_searches(p,c['move'],history),'eval_stick_reference':refs.get(c['move'])})
    return {'id':p['id'],'board':p['board'],'turn':p['turn'],'empties':p['empties'],
        'score':r['score'],'best_moves':r['best_moves'],'test_case_moves':p['verification_moves'],
        'best_move_scope':'test_case_moves only; other legal moves were not searched or ranked',
        'sources':{**{k:p.get(k) for k in ('source','game','pair','selection_order')},
            'eval_stick_file':'bin/problem/eval_stick/eval_stick.jsonl',
            'eval_stick_sha256':digest(ROOT/'bin/problem/eval_stick/eval_stick.jsonl')},
        'eval_stick_candidates':p['candidates'],'checked_moves':checked,
        'tree_stages':[{'requested_moves':t['requested_moves'],'status':t['status'],
            'current_stage':t['current_stage'],'stages':t['stages']}
            for t in r['tree_runs'] if t.get('rule')=='w13'],
        'settings':{'engine_sha256':{k:b['sha256'] for k,b in manifest.get('builds',{}).items()},
            'w1_engine_sha256':{k:b['sha256'] for k,b in manifest.get('w1_manifest',{}).get('builds',{}).items()},
            'resources_sha256':manifest.get('resources'),'threads':28,'hash':{'nnue':28,'pattern':27},
            'helper_source_commit':manifest.get('head'),'helper_source_sha256':manifest.get('helper_source_sha256'),
            'table_rule':'clear once per position; all test-case selfplays precede all test-case V1 searches in one helper'},
        'dates':{'round1_started':first.get('started'),'round1_finished':first.get('finished'),
            'trees':[{'started':t.get('started'),'finished':t.get('finished')} for t in r['tree_runs']]}}


def table(headers,rows):
    return '\n\n'+'\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
        ['| '+' | '.join(str(v).replace('\n',' ') for v in row)+' |' for row in rows])+'\n\n'


def hold_status():
    if (W2/'DECLINED_54.json').exists():return '利用者は2026年10月28日に54局面の追加を決定したが、その後、54局面を計算しないと回答した。調査プログラムは、その回答に従って54局面の計算を行わない。'
    if (W2/'APPROVED_54.json').exists():return '利用者は、2026年10月28日に54局面の追加を決定した。調査プログラムは、8局面の報告後に利用者の開始指示を受けて、54局面の計算を進める。'
    return '利用者は、2026年10月28日に54局面をこのベンチマークに追加すると決定した。調査プログラムは、54局面の調査対象の手215手について、今回の石差を求める計算をまだ始めていない。調査プログラムは、8局面を報告した後、利用者が開始を指示したときに54局面の計算を始める。'


def stats(resolved,group):
    selected=[r for r in resolved if r['position']['group']==group]
    base=[(r,c) for r in selected for c in r['cases']]
    return {'positions':len(selected),'base_completed':len(base),'base_total':22 if group=='eight' else 215,
        'base_mismatches':[{'id':r['position']['id'],**c} for r,c in base if c['S1']!=c['V1']]}


def missing_text(r):
    """Render existing publication reasons without changing the stored records."""
    return '、'.join(s.replace('テストケースの','調査対象の手の')
        .replace('2回目の木','2回目の自己対戦木') for s in r['missing'])


def benchmark_readme(resolved,published):
    from report_text import f5_extension_text
    as_of=datetime.fromisoformat(stamp()).strftime('%Y年%m月%d日%H時%M分')
    example=published[0] if published else resolved[0]
    p=example['position']
    sample={
        'board':p['board'],'turn':p['turn'],'score':example['score'],
        'best_moves':example['best_moves'],'test_case_moves':p['verification_moves'],
        'checked_moves':[{'move':m,'final_value':v} for m,v in example['values'].items()]}
    txt_example=f'{p["board"]} {p["turn"]} {example["score"]} {",".join(example["best_moves"])}'
    json_example=json.dumps(sample,ensure_ascii=False,separators=(',',':'))
    return f'''# 空きマス数41〜50の局面でエンジンの着手を採点するベンチマーク

このベンチマークは、空きマス数が41以上50以下の局面で、エンジンが選んだ手の石損を調べるための資料である。この説明書は、各局面で石差を調べるよう指定された手を、その局面の「指定手」と呼ぶ。このベンチマークは、盤面と手番、指定手、各指定手の石差を含む。利用者は、指定手だけを比較範囲として、エンジンの着手を採点する。

出典ファイル `bin/problem/eval_stick/eval_stick.jsonl` は、2026年10月26日に作成した62局面の盤面・手番と登録済みの手の石差を記録する。今回の調査は、出典ファイルの62局面から先に8局面を選び、その8局面の合計22手を調べている。この説明書は、ニューラルネットワークによる評価方式を使うエンジンを NNUE版、石の配置パターンに基づく評価方式を使うエンジンをパターン版と呼ぶ。「候補手」は、この出典ファイルに登録された手を指す。「元の比較」は、[8局面の選定元の再調査報告書](../../../reports/20261027_1_nnue_error_positions.md) が選定に使った、各版が1局面から1手を選ぶ探索の指定時間を15秒とする比較を指す。選定した8局面のうち、5局面では、各探索に15秒を指定した2回の測定で、NNUE版が2回とも同じ2石損の手を選んだ。残る3局面では、パターン版が2反復とも2石以上損し、NNUE版が2反復とも2石未満の損だった。この選定での石損は、同じ局面の候補手の参照石差の最大値から、各版が選んだ手の参照石差を引いた石数である。参照石差は、出典の局面集 `eval_stick` のファイル `bin/problem/eval_stick/eval_stick.jsonl` に記録された石差である。各局面の盤面と手番は、リンク先の調査報告書の対象表に示す。15秒は、その比較の各探索に指定した時間である。残りの54局面には、石差を調べる対象として指定された合計215手がある。

## 2種類のファイル

局面ファイル [`midgame_best_move.txt`](midgame_best_move.txt) は、採点に使う盤面・手番・最大の石差・指定手内最善手一覧を保存する。詳細ファイル [`midgame_best_move_details.jsonl`](midgame_best_move_details.jsonl) は、局面ファイルの各局面について、調べた手と各手の石差、調査記録を保存する。両ファイルは、同じ局面を同じ行順で1行に1局面ずつ記録する。

「採用石差」は、後述の方法で採点用に採った、指定手1手ごとの石差である。採用石差は、その手を指す前の局面の手番側の最終石数から、相手側の最終石数を引いた石数を表す。

「石損」は、その局面の採点石差から、その手の採用石差を引いた石数である。

### 局面ファイルの形式

局面ファイルは、盤面、手番、採点石差、指定手内最善手一覧の4項目を空白で区切り、見出し行を含まない。「採点石差」は、その局面の指定手の採用石差の最大値である。「指定手内最善手一覧」は、採用石差が採点石差と等しい指定手を、同点の手も省かず並べた一覧である。この一覧は、指定手の中での最善手を表す。

```text
{txt_example}
```

盤面の64文字は、a1、b1、…、h1、a2、…、h8の順に各マスを表し、`X` は黒、`O` は白、`-` は空きを表す。手番の `X` は黒の手番、`O` は白の手番を表す。採点石差の単位は石である。指定手内最善手一覧は、各手の座標をカンマで区切る。座標は、左から右の列をa〜h、上から下の行を1〜8で表し、a1は左上のマスを表す。

### 詳細ファイルの形式

詳細ファイルは、項目名と内容を組にして表すJSON形式の記録を1行ずつ並べる。次の1行は、上の局面の記録から採点に使う項目だけを残した例である。実際の行は、出典や探索設定などの調査記録も含む。自己対戦木の終了記録にある一覧項目 `stages` は、完了した段階ごとに段階番号・M・S・各指定手の石差・累計エンジン秒数・対局手順数・ノード数・記録日時を保存する。各段階の `values` は、指定手の座標を項目名とし、その手の自己対戦木の石差を内容とする。基準は、指定手を指す前の開始局面の手番側である。生成器は、段階1〜段階3の完了時の石差を採用石差の根拠として使わない。終了時の石差は、自己対戦木の調査を終了した時点の、その指定手の自己対戦木の石差である。生成器は、終了記録がある自己対戦木について、段階4がFINALではなく、段階1〜段階3の少なくとも1段階がFINALで、その自己対戦木の累計エンジン秒数が通算上限 `cap_seconds` 以上の場合、その指定手の終了時の石差を採用石差とする。

```json
{json_example}
```

利用者は、盤面の項目 `board` と手番の項目 `turn` で両ファイルの局面を対応付ける。`score` は採点石差、`best_moves` は指定手内最善手一覧、`test_case_moves` はその局面の指定手の一覧を表す。`checked_moves` は各手の調査記録の一覧であり、その中の `move` は手の座標、`final_value` はその手の採用石差を表す。JSONの角括弧は一覧を表す。

生成器は、終了時の石差を採用した指定手について、各手の調査記録に、最後のFINAL段階の番号・M・Sを `last_final_stage`、その段階の石差を `last_final_stage_value`、終了時の石差を `end_value`、木の作成開始以降の累計エンジン秒数を `engine_seconds` に保存する。最後のFINAL段階は、自己対戦木の調査終了までにFINALになった段階のうち、段階番号が最大の段階である。比較項目 `stage_end_differs` は、最後のFINAL段階の石差と終了時の石差が異なる場合に `true`（異なる）、等しい場合に `false`（等しい）となる。生成器は、[8局面の比較調査報告書](../../../reports/20261028_1_yomikiri_selfplay_check.md) と [62局面の収録状況報告書](../../../reports/20261028_2_midgame_best_move_benchmark.md) に、終了時の石差を採用した指定手の全件を表で示す。生成器は、最後のFINAL段階の石差と終了時の石差が異なる指定手の全件を、各報告書の要約にも示す。

## エンジンが選んだ手の採点

利用者は、評価するエンジンに局面ファイルの盤面と手番を与え、そのエンジンが選んだ手を次の3通りに分けて採点する。

- エンジンの着手がその局面の指定手内最善手一覧にある場合、利用者は、その着手の石損を0石とする。
- エンジンの着手がその局面の指定手に含まれ、指定手内最善手一覧にない場合、利用者は、その局面の採点石差から、その着手の採用石差を引いて石損を求める。利用者は、詳細ファイルの各手の調査記録から、着手と座標が等しい手の採用石差を読む。
- エンジンの着手がその局面の指定手に含まれない場合、利用者は、その着手を採点対象外として記録する。利用者は、採点対象外の着手を石損の合計・平均から除外し、平均の分母にも含めない。

## 各手の石差を決めた方法

調査プログラム（初回比較用の `reports/20261028_1_run.py` と、段階ごとの継続調査用の `reports/20261028_1_w13_run.py`）は、指定手1手ごとに、次の2つの石差を比べる。1つ目は、その手を打った後の局面から、NNUE版のエンジンが黒と白の両方をレベル30で打って終局まで進めた1局（自己対戦）の終局時の石差である。2つ目は、元の局面で、根の候補をその手だけに限って終局まで調べる読み切りで得た石差である。

生成器は、自己対戦の石差と読み切りの石差が等しく、利用者が追加調査を指定していない手では、読み切りの石差を採用石差にする。2つの石差が異なる手と、利用者が追加調査を指定した手では、調査プログラムが自己対戦木で石差を調べ直す。自己対戦木は、自己対戦の手順に別の手を書き足して、書き足した手順も終局まで調べ、その結果から石差を求める方法である。生成器は、段階4がFINALなら、その指定手の段階4の石差を採用石差にする。自己対戦木全体のFINALは、後述の段階4で追加対象が1手も残っていない終了状態である。生成器は、終了記録がある自己対戦木について、段階4がFINALではなく、段階1〜段階3の少なくとも1段階がFINALで、その自己対戦木の累計エンジン秒数が通算上限 `cap_seconds` 以上の場合、その指定手の終了時の石差を採用石差とする。終了時の石差は、自己対戦木の調査を終了した時点の、その指定手の自己対戦木の石差である。通算上限は、その自己対戦木で調べる指定手の数×4エンジン時間であり、規則変更前の探索時間も含む。終了記録の `values`（指定手ごとの終了時の石差）は、自己対戦木に保存した終了時の `root_values`（指定手ごとの石差）と同じ内容である。生成器は、この終了記録の `values` を読み、最後のFINAL段階の石差を代用しない。自己対戦木の段階が1段階もFINALではない手、終了記録がない手、計算中の自己対戦木の手について、生成器は採用石差を決めない。

## 制約と収録状況

f5 の延長調査は、50マス空きの局面 `-------------------XOO----XXXO----XOO-----OXOO------------------ X` の指定手f5の自己対戦木を、通算上限を超えて段階1（M=1石、S=2石）がFINALになるまで計算し、段階1がFINALになった時点で停止する作業である。

継続調査用スクリプト・監視処理・延長調査用スクリプトは、次の順に処理を行う。継続調査用スクリプトは `reports/20261028_1_w13_run.py`、延長調査用スクリプトは `reports/20261028_1_w16_run.py` であり、別のプログラムである。監視処理 `reports/20261028_1_launch.py` は、実行中の調査用スクリプトを監視し、終了後に次の調査用スクリプトを起動する。8局面の工程終了記録は、8局面の自己対戦木の調査と f5 の延長調査がいずれも停止したことを記すファイル `reports/data_20261028_1/EIGHT_DONE.json` である。

1. 実行中の継続調査用スクリプトは、49マス空きの局面 `-------------------O-XO----OXO----XXXO---XX-XO-------O---------- O` の指定手c4・d6・e3・b5の自己対戦木を調べる。
2. 継続調査用スクリプトは、43マス空きの局面 `------------------OOOOO--XXOXXX----XOXX----OXXXX-----X---------- O` の指定手h4の自己対戦木を調べる。
3. 継続調査用スクリプトは、最後に `reports/data_20261028_1/EIGHT_DONE.json` へファイルを書こうとする。この保存先には引き継ぎのためのディレクトリが置かれているため、継続調査用スクリプトによるファイルの保存は意図どおり失敗し、継続調査用スクリプトは停止する。
4. 監視処理は、継続調査用スクリプトの停止後に延長調査用スクリプトを起動する。延長調査用スクリプトは、50マス空きの局面 `-------------------XOO----XXXO----XOO-----OXOO------------------ X` の保存済みの指定手f5の自己対戦木と探索記録を引き継ぎ、f5 の延長調査を行う。
5. 延長調査用スクリプトは、8局面の自己対戦木の調査と f5 の延長調査がいずれも停止した後に、8局面の工程終了記録をファイル `reports/data_20261028_1/EIGHT_DONE.json` として保存する。延長調査用スクリプトは、その後の54局面の回答待機と、利用者が計算開始を指示した場合の54局面の計算も担当する。延長調査用スクリプトは、回答待機と54局面の計算で継続調査用スクリプトの関数を使う。

{f5_extension_text(resolved)}
上記の終局までの探索は、浅い探索から深い探索の石差を推定して枝刈りをするMPC（Multi-ProbCut）を使う読み切りである。完全読み（MPC 100%）は、MPCによる枝刈りをせずに終局まで探索する方法である。採用石差は、初手をその指定手に固定して完全読みした石差と等しいとは限らない。自己対戦木は、ある手順の見込み値（レベル30の探索で求めた石差）が、同じ途中局面の同じ手を保存済み手順から逆算した石差より M 石を超えて低い場合に、その手順を書き足さないことがある。手順を追加する判定では、調査プログラムは後述の3条件を同時に使う。見込み値と保存済み手順から逆算した石差は、どちらもその途中局面の手番側を基準とする。Mは見込み値の過小評価に備える補正幅、Sは累積石損の上限である。調査プログラムは、同じ自己対戦木ファイルで、段階1（M=1石、S=2石）、段階2（M=2石、S=2石）、段階3（M=2石、S=3石）、段階4（M=3石、S=3石）を、この順に実行する。調査プログラムは、前の段階と規則変更前のノード・対局手順・探索記録を保持し、後の段階で対局手順を追加する。Lは自己対戦の探索レベル、Eは完全読みへ切り替える空きマス数の上限である。調査プログラムはL=30とE=30を段階間で変えず、30マス空き以下に達した時点で完全読みへ切り替える。累積石損は、指定手の直後から途中ノードまでの各手の石損の合計であり、複数の経路があれば最小の合計を使う。調査プログラムは、余裕が有限で、見込み値+現在の段階のMがノードの石差+余裕以上であり、累積石損が現在の段階のS以下のときだけ手順を追加する。等号の場合も、調査プログラムはその手順を追加する。調査プログラムは、その段階の追加対象がなくなると、その段階をFINALとして段階記録を保存してから次の段階へ進む。調査プログラムは、自己対戦木全体の通算時間上限に達した場合、現在の段階をUNFINISHEDとして、完了済み段階の記録を保持する。誤差分布は参考記録であり、調査プログラムは誤差分布によってMとSを変更しない。そのため、自己対戦木も、より良い手順を見落とす可能性がある。このベンチマークは、指定手に含まれない合法手の良否と石損を判定しない。

生成器は、その局面の指定手1手ごとの採用石差を、上記の方法で1手も欠けずに得られた局面だけを局面ファイルと詳細ファイルに収録する。{as_of}（日本標準時）の再生成時点で、局面ファイルと詳細ファイルは、それぞれ同じ{len(published)}局面を出典の62局面から収録している。

調査方法と項目ごとの説明は、[62局面の調査報告書](../../../reports/20261028_2_midgame_best_move_benchmark.md) にある。途中局面から調べる手順を追加する判断の数式は、[自己対戦木ツールの説明書](../../../src/tools/selfplay_tree/README.md) にある。

## 保存記録からの再生成

利用者は、リポジトリ直下で次のコマンドを実行する。生成器のソースファイルは `src/tools/midgame_best_move/generate.py` である。生成器は、出典ファイルと、今回の自己対戦・探索の記録を保存するフォルダ `reports/data_20261028_1/` の記録を読む。

```powershell
python src/tools/midgame_best_move/generate.py
```

生成器は、局面ファイル、詳細ファイル、この説明書、上記の調査報告書、[8局面の比較調査報告書](../../../reports/20261028_1_yomikiri_selfplay_check.md) の各既存ファイルを上書きする。生成器は、再生成のためのエンジン探索を起動しない。
'''


def write_reports(resolved,history,documents_only=False):
    groups={g:stats(resolved,g) for g in ('eight','other54')}
    if not documents_only:
        write_json(W2/'mismatches.json',{'at':stamp(),**groups})
    all_cases=[];round2=[]
    for r in resolved:
        p=r['position']
        for c in r['cases']:
            all_cases.append({**c,'id':p['id'],'group':p['group']})
            d=r['decisions'][c['move']];t=d.get('tree')
            if t:
                value=t['values'].get(c['move']);final=d['value'] is not None
                verdict='undecided' if not final else 'agreement_confirmed' if value==c['V1']==c['S1'] else 'selfplay_wrong' if value==c['V1'] else 'yomikiri_wrong' if value==c['S1'] else 'both_wrong'
                round2.append({'round':2,'id':p['id'],'group':p['group'],'move':c['move'],'T':value,
                    'V1':c['V1'],'S1':c['S1'],'status':t['status'],'verdict':verdict,
                    'T_equals_V1':value==c['V1'],'T_equals_S1':value==c['S1'],
                    'engine_seconds':t['engine_seconds'],'lines':t['lines'],'M':t['M'],
                    **{k:d[k] for k in END_VALUE_FIELDS if k in d},
                    'stages':t.get('stages',[]),'current_stage':t.get('current_stage')})
    if not documents_only:
        atomic_write_text(DATA/'cases.jsonl',''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in all_cases+round2))
    eight_m=groups['eight']['base_mismatches'];eight_second=[c for c in round2 if c['group']=='eight']
    mismatch_keys={(c['id'],c['move']) for c in eight_m}
    counts=Counter(c['verdict'] for c in eight_second if (c['id'],c['move']) in mismatch_keys)
    counts['undecided']+=sum(not any(t['id']==m['id'] and t['move']==m['move'] for t in eight_second) for m in eight_m)
    if not documents_only:
        write_json(DATA/'mismatches.json',{'at':stamp(),'round1':{'count':len(eight_m),'cases':eight_m,
            'complete':groups['eight']['base_completed']==22,'completed_cases':groups['eight']['base_completed'],'total_cases':22},
            'round2':eight_second,'counts':dict(counts),'other54':groups['other54']})
    finals={}
    for r in resolved:
        if r['position']['group']!='eight':continue
        p=r['position'];loss={m:r['score']-r['values'][m] if r['complete'] else None for m in p['chosen']}
        finals[p['id']]={'values':r['values'],'best_moves':r['best_moves'],'chosen':p['chosen'],'chosen_loss':loss,
            'verdict':'未確定' if not r['complete'] else '実際の石損あり' if any(v>=1 for v in loss.values()) else '石損なし',
            'comparison_scope':'test-case moves only','missing':r['missing']}
    if not documents_only:
        write_json(DATA/'final_values.json',finals)
    from report_text import write_documents
    write_documents(ROOT,resolved,history,groups,round2,finals,prior_searches)
    return groups


def regenerate_documents():
    """Render reports only; never refresh or write experiment/publication data."""
    history=read_json(W2/'history_index.json',{}).get('records',{})
    resolved=[resolve(p,history) for p in inputs()]
    return write_reports(resolved,history,documents_only=True)


def main(log=True):
    history=refresh_history();resolved=[resolve(p,history) for p in inputs()]
    published=sorted((r for r in resolved if r['complete']),key=lambda r:(-r['position']['empties'],r['position']['id']))
    manifest=read_json(W2/'build/manifest.json',read_json(DATA/'build/manifest.json',{}))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    text=''.join(f'{r["position"]["board"]} {r["position"]["turn"]} {r["score"]} {",".join(r["best_moves"])}\n' for r in published)
    lines=''.join(json.dumps(details(r,history,manifest),ensure_ascii=False,separators=(',',':'))+'\n' for r in published)
    previous=read_json(W2/'publication.json',{})
    fingerprint=hashlib.sha256((text+lines).encode()).hexdigest()
    atomic_write_text(OUTPUT/'midgame_best_move.txt',text)
    atomic_write_text(OUTPUT/'midgame_best_move_details.jsonl',lines)
    atomic_write_text(OUTPUT/'README.md',benchmark_readme(resolved,published))
    groups=write_reports(resolved,history)
    publication={'at':stamp(),'published':len(published),'pending':len(resolved)-len(published),'sha256':fingerprint,
        'position_ids':[r['position']['id'] for r in published]}
    write_json(W2/'publication.json',publication)
    if log:
        note(f'局面集を原データから再生成。収録{len(published)}局面、未収録{len(resolved)-len(published)}局面。')
        if fingerprint!=previous.get('sha256'):
            with (DATA/'commits_to_make.md').open('a',encoding='utf8') as stream:
                stream.write(f'\n- {stamp()}: `bin/problem/midgame_best_move/README.md`、`midgame_best_move.txt`、`midgame_best_move_details.jsonl` を更新。収録{len(published)}局面。\n')
    return {'publication':publication,'groups':groups,'resolved':resolved}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--quiet',action='store_true')
    ap.add_argument('--documents-only',action='store_true')
    args=ap.parse_args()
    if args.documents_only:
        regenerate_documents()
        print('Regenerated the two reports and their search tables only.')
    else:
        result=main(not args.quiet)
        print(json.dumps(result['publication'],ensure_ascii=False))
