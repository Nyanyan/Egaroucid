"""Render documentation from resolved records without running searches."""
import json
import re
from datetime import datetime, timedelta, timezone

from driver import atomic_write_text, read_json, stamp


F5_EXTENSION_DEFINITION = 'f5 の延長調査は、50マス空きの局面 `-------------------XOO----XXXO----XOO-----OXOO------------------ X` の指定手f5の自己対戦木を、通算上限を超えて段階1（M=1石、S=2石）がFINALになるまで計算し、段階1がFINALになった時点で停止する作業である。'


def record_time(value):
    return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=9))).strftime('%Y年%m月%d日%H時%M分%S秒（日本標準時）')


def continuation_record(root, resolved):
    """Render the handoff history only where durable records support it."""
    data = root / 'reports/data_20261028_1'
    records = {r['position']['board']: t for r in resolved if r['position']['turn'] == 'O'
               for t in r['tree_runs'] if t.get('rule') == 'w13'}
    white49 = records.get('-------------------O-XO----OXO----XXXO---XX-XO-------O----------', {})
    white43 = records.get('------------------OOOOO--XXOXXX----XOXX----OXXXX-----X----------', {})
    extensions = [t['extension'] for r in resolved
                  if r['position']['board'] == '-------------------XOO----XXXO----XOO-----OXOO------------------'
                  and r['position']['turn'] == 'X'
                  for t in r['tree_runs'] if t.get('extension', {}).get('rule') == 'w16']
    extension = extensions[-1] if extensions else {}
    marker = read_json(data / 'EIGHT_DONE.json', {}) if (data / 'EIGHT_DONE.json').is_file() else {}
    controller = read_json(data / 'controller.json', {})
    supervisor = read_json(data / 'supervisor.json', {})
    steps = []
    if (white49.get('status') == 'UNFINISHED' and white49.get('finished')
            and white49.get('engine_seconds', 0) >= white49.get('cap_seconds', float('inf'))):
        text = (f'継続調査用スクリプトは、{record_time(white49["finished"])}に、49マス空きの局面 '
                '`-------------------O-XO----OXO----XXXO---XX-XO-------O---------- O` の指定手c4・d6・e3・b5の自己対戦木を、'
                f'通算上限{white49["cap_seconds"]:.0f}エンジン秒に達したため段階{white49["current_stage"]}で停止した。')
        stage1 = next((s for s in white49.get('stages', []) if s['stage'] == 1 and s['status'] == 'FINAL'), None)
        if stage1 and white49['values'] == stage1['values']:
            text += '各指定手の終了時の石差は、その指定手の段階1の完了時の石差と等しかった。'
        steps.append(text)
    else:
        steps.append('保存記録には、49マス空きの局面 `-------------------O-XO----OXO----XXXO---XX-XO-------O---------- O` の自己対戦木が通算上限で停止した終了記録がない。')
    if white43.get('status') == 'FINAL' and white43.get('current_stage') == 4 and white43.get('finished'):
        steps.append(f'継続調査用スクリプトは、{record_time(white43["started"])}から、43マス空きの局面 '
                     '`------------------OOOOO--XXOXXX----XOXX----OXXXX-----X---------- O` の指定手h4の自己対戦木を調べ、'
                     f'{record_time(white43["finished"])}に段階4をFINALにした。'
                     f'指定手h4の段階4の石差は{white43["values"]["h4"]:+}石であり、自己対戦木の累計エンジン秒数は{white43["engine_seconds"]:.3f}秒だった。')
    else:
        steps.append('保存記録には、43マス空きの局面 `------------------OOOOO--XXOXXX----XOXX----OXXXX-----X---------- O` の指定手h4の段階4がFINALになった終了記録がない。')
    gate = read_json(data / 'w16/released_eight_gate/w16_gate.json', {})
    progress = (data / 'progress.md').read_text(encoding='utf-8') if (data / 'progress.md').is_file() else ''
    errors = (data / 'run_stderr.log').read_text(encoding='utf-8') if (data / 'run_stderr.log').is_file() else ''
    failures = [at for at in re.findall(r'^- ([^\s]+): 制御終了値 1、試行 1/3。', progress, re.MULTILINE)
                if white43.get('finished', '~') <= at <= extension.get('started', '')]
    if failures and gate.get('owner') == '20261028_1_w16' and 'PermissionError:' in errors and 'EIGHT_DONE.json' in errors:
        steps.append(f'継続調査用スクリプトは、8局面の工程終了記録を保存しようとしたが、保存先には延長調査用スクリプトへ処理を引き継ぐためのディレクトリが置かれていた。'
                     f'そのため、継続調査用スクリプトによるファイルの保存は意図どおり失敗した。'
                     f'監視処理は、{record_time(failures[-1])}に、継続調査用スクリプトが終了値1で停止したことを記録した。')
    else:
        steps.append('保存記録からは、継続調査用スクリプトによる8局面の工程終了記録の保存が意図どおり失敗した日時を確認できない。')
    handoff = ('監視処理は、継続調査用スクリプトの停止後に延長調査用スクリプトを起動した。'
               if failures and supervisor.get('attempt', 0) >= 2
               and supervisor.get('worker_pid') == controller.get('pid') else '')
    if extension.get('started'):
        text = handoff + f'延長調査用スクリプトは、{record_time(extension["started"])}に、保存済みの自己対戦木と探索記録を引き継いで f5 の延長調査を開始した。'
        if extension.get('status') == 'completed' and extension.get('finished'):
            text += f'延長調査用スクリプトは、{record_time(extension["finished"])}に段階1をFINALにして、f5 の延長調査を終了した。'
        steps.append(text)
    else:
        steps.append('保存記録には、延長調査用スクリプトが f5 の延長調査を開始した記録がない。')
    if marker.get('rule') == 'w16' and marker.get('f5_extension', {}).get('status') == 'completed' and marker.get('at'):
        steps.append(f'延長調査用スクリプトは、{record_time(marker["at"])}に、8局面の自己対戦木の調査と f5 の延長調査がいずれも停止したことを、8局面の工程終了記録に保存した。'
                     + waiting(root) + '延長調査用スクリプトは、回答待機と54局面の計算で継続調査用スクリプトの関数を使う。')
    else:
        steps.append('保存記録には、延長調査用スクリプトが8局面の工程終了記録を保存した記録がない。')
    introduction = ('次の一覧は、自己対戦木の終了記録、8局面の工程終了記録、調査用スクリプトの状態記録、監視処理の記録から、調査の経過を示す。'
                    '継続調査用スクリプトは `reports/20261028_1_w13_run.py`、延長調査用スクリプトは `reports/20261028_1_w16_run.py` であり、別のプログラムである。'
                    '監視処理 `reports/20261028_1_launch.py` は、実行中の調査用スクリプトを監視し、終了後に次の調査用スクリプトを起動する。'
                    '8局面の工程終了記録は、8局面の自己対戦木の調査と f5 の延長調査がいずれも停止したことを記すファイル `reports/data_20261028_1/EIGHT_DONE.json` である。')
    return introduction + '\n\n' + '\n'.join(f'{i}. {text}' for i, text in enumerate(steps, 1))


def table(headers, rows):
    return '\n\n' + '\n'.join([
        '| ' + ' | '.join(headers) + ' |',
        '|' + '|'.join(['---'] * len(headers)) + '|',
        *['| ' + ' | '.join(str(v).replace('\n', ' ') for v in row) + ' |' for row in rows],
    ]) + '\n\n'


TERMS = [
    ['自己対戦木作成プログラム・生成器・補助プログラム', '自己対戦木作成プログラム（ソース `src/tools/selfplay_tree/driver.py`）は、自己対戦木の作成・保存と探索を管理する。生成器（ソース `src/tools/midgame_best_move/generate.py`）は保存記録から収録判定と文書作成を行う。補助プログラム（ソース `src/tools/selfplay_tree/helper.cpp`）は自己対戦木作成プログラムから命令を受けてエンジンを動かす。初回調査用スクリプト（ソース `reports/20261028_1_run.py`）は1回目の自己対戦と読み切りを実行して両石差を比較する。継続調査用スクリプト（ソース `reports/20261028_1_w13_run.py`）は49マス空きの局面 `-------------------O-XO----OXO----XXXO---XX-XO-------O---------- O` の指定手c4・d6・e3・b5の自己対戦木と、その後の43マス空きの局面 `------------------OOOOO--XXOXXX----XOXX----OXXXX-----X---------- O` の指定手h4の自己対戦木の調査を担当する。延長調査用スクリプト（ソース `reports/20261028_1_w16_run.py`）は、引き継ぎ後の f5 の延長調査と54局面の回答待機・計算を担当する。監視処理（ソース `reports/20261028_1_launch.py`）は、継続調査用スクリプトの停止後に延長調査用スクリプトを起動する。', '調査・集計・エンジン操作の担当'],
    ['NNUE版・パターン版', 'NNUE（Efficiently Updatable Neural Network）は、学習したニューラルネットワークで盤面から石差を予測する評価方式である。NNUE版はこの方式を使う実行ファイル、パターン版は石の配置パターンで盤面を評価する実行ファイルである。使用ファイルは詳細の実行条件に示す。', '評価方式が異なる2種類のエンジン'],
    ['MPC・読み切り・完全読み', 'MPC（Multi-ProbCut）は、浅い探索の結果から深い探索の石差を推定して枝刈りをする方法である。読み切りは、MPCによる枝刈りを使って終局まで読む探索である。完全読み（MPC 100%）は、読み切りとは別の探索であり、MPCによる枝刈りをせずに終局まで読む。100%はMPCによる枝刈りをしない設定であり、各局面の石差が正しい確率ではない。完全読みでも、石差を変えないと判定できる手順を省く枝刈りは行う。', '終局まで読む2種類の探索'],
    ['局面の識別番号（局面ID）', '局面IDは、盤面と手番の組に付けた16文字の識別番号である。盤面の64文字はa1、b1、…、h1、a2、…、h8の順であり、`X` は黒、`O` は白、`-` は空きである。盤面の後の `X` は黒の手番、`O` は白の手番を表す。生成器は記録内でこの番号を使い、本文では64文字の盤面と手番を示す。', '記録間で局面を対応付ける番号'],
    ['指定手・テストケース', '指定手は、開始局面から最初に指す手として石差の調査を指定された手である。1件のテストケースは、開始局面と指定手1手の組である。同じ座標でも開始局面が違えば別件と数える。', '石差を調べる局面と手の組'],
    ['1回目・自己対戦石差・読み切り石差', '初回調査用スクリプトは、自己対戦と読み切りを比較するプログラムである。1回目は工程名である。自己対戦は、NNUE版が1局の黒と白の両方を担当する対局である。初回調査用スクリプトは、指定手1手を初手とする自己対戦を1局行い、その終局石差を自己対戦石差とする。その後、初回調査用スクリプトは同じ開始局面の初手をその1手に限定し、MPC 93%・98%・99%のうち指定された設定の読み切りで読み切り石差を求める。記録内の数値項目 `S1` と `V1` は、順に自己対戦石差と読み切り石差である。', '1局の対局と1手限定の探索を比べる工程'],
    ['一致・不一致手', 'この報告書は、同じテストケースの自己対戦石差と読み切り石差が等しい場合を一致と呼ぶ。不一致手は、この2種類の石差が異なる指定手である。', '1回目の2種類の石差が等しいかどうか'],
    ['追加調査を指定した指定手', '追加調査を指定した指定手は、利用者が自己対戦木による追加調査を依頼した指定手である。利用者は、この手について、1回目の2種類の石差が等しくても自己対戦木で再調査するよう指定した。該当する手は、局面IDの先頭6文字が `424c0b` のb5と `65042b` のh4である。この2手は1回目の22件にも含まれる。', '一致しても追加調査する2手'],
    ['自己対戦木・2回目', '自己対戦木は、局面をノード、着手とパスをノード間のつながりとして保存する構造である。自己対戦木作成プログラムは、複数の対局手順を保存し、各手順の末端の完全読みから石差を逆算する。2回目は、不一致手と追加調査を指定した指定手を自己対戦木で調べる工程名であり、対局回数ではない。', '複数の対局手順を追加して比べる工程'],
    ['自己対戦木の石差', '自己対戦木の石差は、2回目で、開始局面の指定手1手について保存済み手順から逆算した石差である。自己対戦木作成プログラムは、各ノードからつながる子の保存石差の符号を反転し、その最大値を親ノードの保存石差とする。最大化の対象は、石差を数値で保存した子だけである。', '2回目で求めた指定手ごとの石差'],
    ['採用石差・採点石差・指定手内最善手', '採用石差は、収録規則に従って採点に使う指定手1手の石差である。採点石差は、同じ開始局面の指定手の採用石差の最大値である。指定手内最善手は、採用石差が採点石差と等しい手であり、同点の手も含む。', '手ごとの採点値と指定手内の最大値'],
    ['レベル30', 'レベル30は、空きマス数から探索深さとMPC設定を選ぶエンジンの設定名である。常に探索深さ30という意味ではない。対応は方法の表に示す。', '空きマス数に応じた探索設定'],
    ['L・E・未解決局面', 'Lは自己対戦の探索レベルであり、今回は30とする。Eは自己対戦を完全読みへ切り替える空きマス数の上限であり、今回は30マスとする。未解決局面は、自己対戦木に石差を数値で保存していない局面である。', '自己対戦の探索設定と完全読みへの切り替え条件'],
    ['置換表・スレッド・`hash`', '置換表は、探索済み局面の石差と探索深さなどを再利用する表である。スレッドは、1実行ファイル内で探索を分担する実行単位である。`hash` は登録領域の基本数を2のべき乗で指定する指数であり、設定28は2の28乗を指定する。', '探索記録の再利用と並列数・保存容量の設定'],
    ['見込み値・途中手の比較石差', '見込み値は、途中局面でレベル30が選んだ手の予測石差である。途中手の比較石差は、同じ途中局面の同じ手について、保存済み手順の末端から逆算した石差である。両方の基準は、その手を指す前の途中局面の手番側である。', '途中の手の予測と保存手順から求めた石差'],
    ['余裕・M（独自用語）', '余裕は、開始局面の指定手それぞれの自己対戦木の石差を変えずに許される、途中ノードの保存石差の上昇幅である。上昇幅の制限がない場合、自己対戦木作成プログラムは余裕を無限大とする。記録内の `rise` は余裕を表す。Mは見込み値の過小評価に備える補正幅であり、後述の段階ごとに1石、2石、2石、3石とする。', '追加する手順を選ぶための幅'],
    ['累積石損・S', '累積石損は、指定手の直後から対象ノードまでの経路上の各手の石損を足した石数である。複数の経路があれば最小の合計を使う。指定手自体の石損は数えず、親または子の少なくとも一方の石差が未知なら、その親子間の石損は0石とする。Sは累積石損の上限であり、後述の段階ごとに2石、2石、3石、3石とする。', '経路上で積み重なった石損の上限'],
    ['`FINAL`・`UNFINISHED`', '各段階の `FINAL` は、その段階のMとSで追加対象がなくなった状態である。自己対戦木全体の `FINAL` は、段階4（M=3石、S=3石）で追加対象がない終了状態である。段階1（M=1石、S=2石）、段階2（M=2石、S=2石）、段階3（M=2石、S=3石）は、段階4に先立って、この順に実行する段階である。各段階の追加対象は、余裕が有限、見込み値+その段階のM≥ノードの石差+余裕、累積石損≤その段階のSの3条件を同時に満たす手である。UNFINISHEDは、段階4がFINALではない自己対戦木の調査終了状態である。終了記録が項目 `extension.status` に `completed` を保存している場合、UNFINISHEDは、利用者が承認した f5 の延長調査の終了を表す。終了記録がその項目に `completed` を保存していない場合、UNFINISHEDは、通算上限に達した終了を表す。生成器は、終了記録がある自己対戦木について、段階4がFINALではなく、段階1〜段階3の少なくとも1段階がFINALで、その自己対戦木の累計エンジン秒数が通算上限 `cap_seconds` 以上の場合、その指定手の終了時の石差を採用石差とする。終了時の石差は、自己対戦木の調査を終了した時点の、その指定手の自己対戦木の石差である。状態名 `RUNNING` は、自己対戦木全体の調査が計算中であることを表す。', '規則による終了と時間切れの区別'],
    ['エンジン時間', 'エンジン時間は、今回実行した各探索の開始から応答または中断までの経過秒数の合計である。28スレッドでも、経過1秒は1秒として数え、28秒とは数えない。保存済み探索記録の再利用だけなら加算は0秒である。', '探索が動いた経過時間の合計'],
    ['PV', 'PV（Principal Variation）は、読み切り後に置換表から復元できた範囲の手順である。PVは実際の自己対戦手順とは別の記録であり、終局まで続くとは限らない。', '探索後の置換表から復元した手順'],
    ['JSON・SHA-256', 'JSONは項目名と内容を組にする記録形式である。SHA-256は、ファイル内容から識別値を計算する方法であり、実行ファイルと盤面評価用データの内容を作成記録の識別値と照合するために使う。', '記録の形式とファイル内容の識別方法'],
]

SOURCE = '''元データの局面集 `eval_stick` は、2026年10月26日に作成した、41〜50マス空きの62局面と各局面の候補手を含む資料である。出典ファイルは `bin/problem/eval_stick/eval_stick.jsonl` である。「候補手」は、この出典ファイルに登録された手を指す。「参照石差」は、各候補手についてパターン版の読み切りで求めた、開始局面の手番側から見た石差を指す。

元データ作成時の測定プログラムは、NNUE版とパターン版をそれぞれ8スレッドで動かし、1局面から1手を選ぶ探索の指定時間を15秒とした。この「15秒比較」では、測定プログラムは、各版が62局面の着手を1回ずつ選ぶ測定を2反復し、各探索前に置換表を初期化した。15秒は指定時間であり、実経過時間が必ず15秒という意味ではない。条件の出典は、元データの作成報告書 `reports/20261026_3_eval_stick.md` である。「15秒比較の選択手」は、その測定で各版が選んだ手を指す。元データでの石損は、同じ局面の候補手の参照石差の最大値から、その選択手の参照石差を引いた石数である。

再調査の準備用スクリプト `reports/20261027_1_prepare.py` は、15秒比較の記録から先に調べる8局面を選んだ。選定条件の出典は、再調査報告書 `reports/20261027_1_nnue_error_positions.md` である。選定した8局面のうち、5局面ではNNUE版が15秒を指定した2反復とも同じ2石損の手を選んだ。残る3局面では、パターン版が2反復とも2石以上損し、NNUE版が2反復とも2石未満の損だった。この選定での石損は、同じ局面の候補手の参照石差の最大値から、各版が選んだ手の参照石差を引いた石数である。参照石差は、出典の局面集 `eval_stick` のファイル `bin/problem/eval_stick/eval_stick.jsonl` に記録された石差である。各局面の盤面・手番と、石損を再判定する手を選んだエンジンの種類は、次の対象表に示す。

8局面の指定手は、初回の作業指示書 `reports/data_20261028_1/codex/w1_yomikiri_selfplay_check_work_order.md` の表に指定された合計22手である。22手は、局面と座標の組を1件として数えた件数である。次の表は、全22件と、石損の再判定対象である15秒比較の選択手を示す。
'''

TARGETS = [
    ['6cb3e5', 'g3、g4', 'NNUE版：g4'], ['c4315e', 'b5、c3', 'NNUE版：c3'],
    ['e0b46b', 'c3、d2、f5', 'NNUE版：c3'], ['424c0b', 'b5、c4、d6、e3', 'パターン版：e3'],
    ['197ed4', 'e2、f5', 'パターン版：e2'], ['746f1b', 'c3、f7、g6', 'パターン版：f7'],
    ['65042b', 'b5、c6、h4', 'NNUE版：h4'], ['cadda0', 'b5、b6、g3', 'NNUE版：g3'],
]

METHOD = '''初回調査用スクリプト `reports/20261028_1_run.py` と継続調査用スクリプト `reports/20261028_1_w13_run.py` は、自己対戦木作成プログラムを使って自己対戦と探索を順に実行する。生成器は、保存記録から収録判定と文書作成を行う処理であり、ソースは `src/tools/midgame_best_move/generate.py` である。補助プログラムは、自己対戦木作成プログラムから探索命令を受けてエンジンを動かす処理であり、ソースは `src/tools/selfplay_tree/helper.cpp` である。

### 石差の基準

開始局面は、指定手を指す前の盤面と手番の組である。自己対戦石差・読み切り石差・自己対戦木の石差・採用石差・採点石差は、開始局面の手番側の最終石数から相手側の最終石数を引いた石数である。自己対戦木作成プログラムは、途中で手番が変わっても、この5種類の石差の基準を変えない。一方、見込み値・途中手の比較石差・各ノードの保存石差は、その途中ノードの手番側を基準とする。

終局時に石数差が正なら、補助プログラムはその差に空きマス数を加える。石数差が負なら、補助プログラムはその差から空きマス数を引く。石数差が0なら、補助プログラムは空きマスがあっても最終石差を0石とする。勝者への空きマスの加算に加えて敗者の石数を減らす処理は行わない。

### 1回目：自己対戦と読み切りの比較

初回調査用スクリプトは、開始局面ごとに、最初の自己対戦の前に置換表に保存した探索結果を1回消す。初回調査用スクリプトは、各指定手を初手として、NNUE版が1局の黒と白の両方を担当する自己対戦を、指定手ごとに1局行う。例えば指定手が3手なら、初回調査用スクリプトは初手を変えて3局行う。探索深さは、先へ読む石を置く回数であり、パスは数えない。NNUE版のレベル30は、探索設定のソース `src/engine/level.hpp` に従い、次の探索深さとMPC設定を選ぶ。他の実行条件は、後述の実行条件に示す。
'''

LEVELS = [['37マス以上', '30', '74%'], ['35〜36マス', '空きマス数と同じ', '93%'],
          ['33〜34マス', '空きマス数と同じ', '98%'], ['31〜32マス', '空きマス数と同じ', '99%'],
          ['30マス以下', '空きマス数と同じ', '100%']]

METHOD_REST = '''自己対戦が30マス空き以下に達したら、補助プログラムはその局面から終局まで完全読みする。合法手がない側はパスする。初回調査用スクリプトは、同じ開始局面の指定手の自己対戦をすべて終えた後、同じ補助プログラムと置換表を使い、初手を指定手1手だけに限定した読み切りを指定手ごとに行う。初手の次からは、補助プログラムは合法手を1手に限定しない。

各読み切りでは、補助プログラムは探索窓の下限を−64石、上限を+64石に指定する。探索窓は、探索開始時に指定する石差の下限・上限であり、全合法手を調べるという意味ではない。出典ファイルのMPC設定が88%なら93%、93%なら98%、98%なら99%を、補助プログラムは1回目の読み切りに使う。保持した置換表のうち、エンジンは必要な探索深さとMPC設定などの再利用条件を満たす記録を使う。読み切り後のPVでは、補助プログラムは残りの探索深さ以上、要求MPC設定以上、置換表に保存した評価範囲の下限と上限が等しい記録だけをたどり、条件を満たす記録がない局面で復元を止める。

### 2回目：不一致手と追加調査を指定した指定手の自己対戦木

8局面の不一致手は、`424c0b` のc4・d6・e3と `197ed4` のf5である。自己対戦木作成プログラムは、この4手と追加調査を指定した指定手2手を2回目で調べる。残り54局面を計算する場合、自己対戦木作成プログラムは、その54局面の1回目で生じた不一致手だけを2回目で調べる。

自己対戦木作成プログラムは、対象の手の1回目の対局手順を自己対戦木に取り込み、末端の完全読みから石差を逆算する。対局手順は、指定手の直後から、着手・パスを経て、完全読みした局面または終局に至る並びである。自己対戦木作成プログラムは、各ノードの手番側を基準とする保存石差を使って余裕を計算し、余裕の計算自体のためには探索しない。

余裕が無限大ではない途中ノードでは、自己対戦木作成プログラムは、そのノードから自己対戦木にまだつながっていない合法手を対象に、NNUE版のレベル30で1手を選ぶ。この報告書は、そのノードから自己対戦木につながっていない合法手を「未探索手」と呼ぶ。未探索手にも過去のエンジン探索記録が存在する場合がある。余裕が無限大なら、自己対戦木作成プログラムは未探索手を照会しない。また、自己対戦木作成プログラムは、指定した各指定手の直後から末端まで、子の保存石差の符号を反転して、そのノードの手番側から見た各手の石差を求める。自己対戦木作成プログラムは、求めた石差が最大の手を順に1手ずつたどる。その各手順上の、完全読みを終えておらず、両者の合法手がなくなる終局にも達していない途中局面では、自己対戦木作成プログラムはパターン版のレベル30にも合法手を限定せずに探索して1手を選ばせる。

保存手順から逆算した手の石差が最大で同点の場合、自己対戦木作成プログラムは、左右反転の有無と90度ずつの4回転を組み合わせた8通りの盤面から、64文字の盤面文字列が辞書順で最小の向きを保存に使う。その向きの座標を、列a〜h、同じ列では行1〜8の順に比べ、最初の手を選ぶ。盤面と手番が等しいノードは、異なる対局手順から到達しても共有する。

途中ノードの探索で選ばれた手がまだ自己対戦木につながっておらず、余裕が有限で、「見込み値 + M >= そのノードの保存石差 + 余裕」と「累積石損 ≤ S」の両方を満たすなら、自己対戦木作成プログラムはその手を追加対象とする。自己対戦木作成プログラムは、等号の場合もその手を追加対象にする。自己対戦木作成プログラムは、追加対象の手の直後から自己対戦を行う。手順が30マス空き以下の未解決局面に達すると、同じプログラムはその局面を完全読みし、その結果を手順の末端として保存し、その手順をそれ以上延ばさない。追加のたびに、自己対戦木作成プログラムはノードの石差、余裕、累積石損を計算し直す。

自己対戦木作成プログラムは、追加対象がなくなった時点または時間上限に達した時点で、誤差分布（予測からの差を空きマス数帯ごとに数える記録）を保存するため、NNUE版が自己対戦中または未探索手の照会で選んだ手について、見込み値と途中手の比較石差が両方得られた観測を数える。重複の単位は「ノード・探索記録の識別値・手」の3項目の組である。探索記録の識別値は、後述の実行ファイル・盤面評価用データ・盤面・命令引数などの入力条件を組にしてSHA-256で計算した値である。自己対戦木作成プログラムは「途中手の比較石差 − 見込み値 > M」を満たす観測を超過件数として数え、絶対誤差やMと等しい差はこの件数に含めない。

自己対戦木作成プログラムは、同じ自己対戦木ファイルで、段階1（M=1石、S=2石）、段階2（M=2石、S=2石）、段階3（M=2石、S=3石）、段階4（M=3石、S=3石）を、この順に実行する。自己対戦木作成プログラムは、前の段階と規則変更前のノード・対局手順・探索記録を保持し、後の段階で対局手順を追加する。自己対戦木作成プログラムは、探索レベルL=30と完全読みへの切り替えE=30を段階間で変更しない。自己対戦木作成プログラムは、指定手の直後の累積石損を0石とし、各ノードの手番側を基準とする保存石差をvalueとし、親Pから子Cへ進む手の石損をvalue(P)+value(C)として経路に加算する。複数の経路が同じノードへ到達する場合、自己対戦木作成プログラムは各経路の合計の最小値を使う。自己対戦木作成プログラムは、親または子の少なくとも一方の石差が未知なら、その親子間の石損を0石とする。自己対戦木作成プログラムは、パスも含めて各子ノードの累積石損を、その子につながる親ノード全件の計算後に求める順序で、累積石損を計算する。

自己対戦木作成プログラムは、現在の段階のMとSについて、余裕が有限、見込み値+M≥保存石差+余裕、累積石損d≤Sの3条件を同時に満たす追加対象がなくなると、その段階をFINALとする。自己対戦木作成プログラムは、完了した段階ごとに、段階番号・M・S・各指定手の石差・木の作成開始以降の累計エンジン秒数・対局手順数・ノード数・記録日時を、木の状態の一覧項目 `stages` に保存する。自己対戦木作成プログラムは、その記録を保存してから次の段階へ進む。段階4がFINALになった場合だけ、自己対戦木全体の終了状態がFINALになる。自己対戦木が時間上限に達した場合、自己対戦木全体の終了状態は現在の段階でUNFINISHEDになり、自己対戦木作成プログラムは完了済み段階の記録を保持する。生成器は、終了記録がある自己対戦木について、段階4がFINALではなく、段階1〜段階3の少なくとも1段階がFINALで、その自己対戦木の累計エンジン秒数が通算上限 `cap_seconds` 以上の場合、その指定手の終了時の石差を採用石差とする。誤差分布は参考記録であり、自己対戦木作成プログラムは誤差分布をMの変更にも終了判定にも使わない。余裕と累積石損の式は、[自己対戦木の説明書](../src/tools/selfplay_tree/README.md#石差の逆算と余裕の計算式) に示す。

{continuation_record}

次の表は、各自己対戦木の指定手と通算上限を示す。

自己対戦木作成プログラムは、開始局面ごとに自己対戦木を1つ作る。各自己対戦木の通算上限は、その自己対戦木の指定手の数×4エンジン時間である。次の表は、局面 `-------------------XOO----XXXO----XOO-----OXOO------------------ X` の指定手f5の自己対戦木に適用した元の通算上限を示す。次の表の1行は1つの自己対戦木を表し、各行の時間上限は、その行の指定手を含む自己対戦木全体に適用する。

| 開始局面の盤面と手番 | 指定手 | 指定手の数 | 自己対戦木全体の通算上限 |
|---|---|---:|---|
| `-------------------XOO----XXXO----XOO-----OXOO------------------ X` | f5 | 1件 | 1件×4時間＝4エンジン時間 |
| `-------------------O-XO----OXO----XXXO---XX-XO-------O---------- O` | c4・d6・e3・b5 | 4件 | 4件×4時間＝16エンジン時間 |
| `------------------OOOOO--XXOXXX----XOXX----OXXXX-----X---------- O` | h4 | 1件 | 1件×4時間＝4エンジン時間 |

49マス空きの局面（表の2行目）の16エンジン時間には、2026年10月28日13時25分の規則変更前に使った約4エンジン時間を含む。自己対戦木作成プログラムは、同じ自己対戦木の作成開始以降に実行した探索を規則変更前から通算する。保存済み探索記録の応答を再利用するだけの場合、自己対戦木作成プログラムはエンジン時間を加算しない。自己対戦木作成プログラムは、エンジン探索を同時に1つだけ実行する。

探索記録1件は、1命令の入力条件・応答・開始終了日時・エンジン時間を保存したものであり、置換表全体を保存したものではない。自己対戦木作成プログラムは、評価方式、実行ファイルと盤面評価用データの識別値、スレッド数、置換表設定、盤面、手番、命令種別、レベル、探索深さ、MPC設定、除外手が等しい記録を2回目で再利用する。命令種別には、レベル指定探索、深さ指定探索、完全読み、初手限定探索がある。1回目の自己対戦には、初回調査用スクリプトは保存記録を代用しない。
'''

PUBLICATION = '''生成器は、指定手1手ごとに次の規則で採用石差を決める。

- 自己対戦石差と読み切り石差が等しく、追加調査を指定した指定手ではない手について、生成器は読み切り石差を採用する。
- 不一致手と追加調査を指定した指定手について、生成器は、段階4がFINALなら、その指定手の段階4の石差を採用する。追加調査を指定した指定手の1回目の2種類の石差が等しくても、生成器はその一致だけでは採用しない。
- 生成器は、終了記録がある自己対戦木について、段階4がFINALではなく、段階1〜段階3の少なくとも1段階がFINALで、その自己対戦木の累計エンジン秒数が通算上限 `cap_seconds` 以上の場合、その指定手の終了時の石差を採用石差とする。終了時の石差は、自己対戦木の調査を終了した時点の、その指定手の自己対戦木の石差である。終了記録の `values`（指定手ごとの終了時の石差）は、自己対戦木に保存した終了時の `root_values`（指定手ごとの石差）と同じ内容である。生成器は、この終了記録の `values` を読み、最後のFINAL段階の石差を代用しない。
- 自己対戦木の段階が1段階もFINALではない手、または2回目の終了記録がない手について、生成器は採用石差を決めない。生成器は、計算中の自己対戦木の石差も採用しない。

生成器は、同じ開始局面の各指定手に採用石差がある場合だけ、その局面を局面ファイルと詳細ファイルに収録する。生成器は、同じ開始局面の指定手の採用石差の最大値を採点石差とし、その最大値を取る指定手を同点も含めて指定手内最善手とする。この収録条件は、指定手以外の合法手の石差を求める条件を含まない。
'''

USAGE = '''利用者は、評価したいエンジンを局面ファイルの各盤面・手番で動かし、そのエンジンが選ぶ1手を「評価時の着手」として記録する。評価時の着手は、出典の15秒比較の選択手とは別の測定結果である。利用者は、自分の測定の探索条件とともに、次の規則で採点結果を記録する。

- 評価時の着手が指定手内最善手なら、利用者は石損を0石とする。
- 評価時の着手が指定手に含まれ、指定手内最善手ではない場合、利用者は石損を「採点石差 − その着手の採用石差」とする。
- 評価時の着手が指定手に含まれない場合、利用者はその着手を採点対象外とし、石損の合計・平均と平均の分母（採点対象となった着手の件数）から除く。

自己対戦石差と読み切り石差が等しくても、両者が等しいことだけでは、両者が完全読みの石差と等しいとは保証できない。自己対戦木でも、NNUE版とパターン版がともに改善手を過小評価すれば、追加規則はその手順を見落とし得る。指定手内最善手と石損は指定手の間での判定であり、指定手以外の合法手の良否を表さない。
'''

def waiting(root):
    w2 = root / 'reports/data_20261028_1/w2'
    if (w2 / 'DECLINED_54.json').exists():
        return '利用者は54局面を調査対象に加えると決めた後、54局面を計算しないと回答した。延長調査用スクリプトは54局面の計算を行わない。'
    if (w2 / 'APPROVED_54.json').exists():
        return '利用者は54局面の計算開始を指示した。延長調査用スクリプトは、8局面の工程終了後に54局面の計算を進める。'
    controller = read_json(root / 'reports/data_20261028_1/controller.json', {})
    if controller.get('phase') == 'waiting_54' and controller.get('at'):
        return ('利用者は2026年10月28日に残り54局面の215手も調査対象に加えると決めたが、計算開始の指示はまだ記録されていない。'
                f'延長調査用スクリプトは、{record_time(controller["at"])}から、54局面を計算するか、計算しないかについて利用者の回答を待っている。'
                '延長調査用スクリプトは、利用者が計算開始を指示した場合だけ54局面を計算する。')
    return '利用者は2026年10月28日に残り54局面の215手も調査対象に加えると決めたが、計算開始の指示はまだ記録されていない。延長調査用スクリプトは、8局面の工程終了と報告書の保存後に、54局面を計算するか、計算しないかについて利用者の回答を待つ。'


def f5_extension_text(resolved, include_definition=True):
    board = '-------------------XOO----XXXO----XOO-----OXOO------------------'
    records = [t for r in resolved if r['position']['board'] == board and r['position']['turn'] == 'X'
        for t in r['tree_runs'] if t.get('extension', {}).get('rule') == 'w16']
    text = (F5_EXTENSION_DEFINITION if include_definition else '') + ('利用者は2026年10月28日23時ごろ（日本標準時）、「黒番・50マス空きの局面の f5 だけ、4時間の上限を超えて、段階1が終わるまで計算してよいですか？」という質問に「計算する」と回答し、f5 の延長調査を承認した。延長調査用スクリプト `reports/20261028_1_w16_run.py` は、f5 の延長調査を、エンジン時間の上限を設けずに行う。延長調査用スクリプトは、段階1がFINALになった時点で段階記録と終了記録を保存して、f5 の延長調査を終了する。延長調査用スクリプトは、この自己対戦木の段階2〜段階4を実行しない。\n\n生成器は、終了記録がある自己対戦木について、段階4がFINALではなく、段階1〜段階3の少なくとも1段階がFINALで、その自己対戦木の累計エンジン秒数が通算上限 `cap_seconds` 以上の場合、その指定手の終了時の石差を採用石差とする。終了時の石差の採用条件は、通算上限で停止した自己対戦木と、利用者が承認した f5 の延長調査を終えた自己対戦木の両方に適用する。f5 の自己対戦木の累計エンジン秒数は、延長調査後には通算上限14400秒を超える。\n\n')
    if records and records[-1]['extension']['status'] == 'completed':
        record = records[-1]
        stage = record['stages']
        if (record['status'] != 'UNFINISHED' or record['cap_seconds'] != 14400
                or len(stage) != 1 or stage[0]['stage'] != 1 or stage[0]['status'] != 'FINAL'
                or record['engine_seconds'] <= 14400):
            raise RuntimeError('f5 extension documentation record mismatch')
        extension = record['extension']
        text += (f'保存済みの終了記録によると、延長調査用スクリプトは、延長前にf5の自己対戦木が使った累計エンジン秒数{extension["engine_seconds_before_extension"]:.3f}秒（通算上限14400秒を0.241秒超過）に'
            f'f5 の延長調査が使ったエンジン秒数{extension["extension_engine_seconds"]:.3f}秒を加えて、累計{record["engine_seconds"]:.3f}秒のエンジン時間で段階1をFINALにした。'
            '指定手f5の自己対戦木全体は、段階4がFINALではないためUNFINISHEDである。'
            f'生成器は、指定手f5の終了時の石差{record["values"]["f5"]}石を採用石差とする。'
            '終了時の石差は段階1の完了時の石差と等しい。')
    else:
        text += ('現在の保存済みの終了記録には、f5 の延長調査を終えた記録がまだない。延長前にf5の自己対戦木が使った累計エンジン秒数は14400.241秒であり、通算上限14400秒を0.241秒超えていた。'
            'f5 の延長調査が終了し、延長調査用スクリプトが終了記録を保存した場合、'
            '生成器は、その終了記録に保存されたf5の終了時の石差を採用石差とする。')
    return text + '\n\n'


def write_documents(root, resolved, history, groups, round2, finals, prior_searches):
    data = root / 'reports/data_20261028_1'
    now = stamp()
    eight_m = groups['eight']['base_mismatches']
    for group, target in [('eight', '20261028_1_yomikiri_selfplay_check.md'), ('all', '20261028_2_midgame_best_move_benchmark.md')]:
        selection = [r for r in resolved if group == 'all' or r['position']['group'] == 'eight']
        published = [r for r in selection if r['complete']]
        pending_eight = sum(not r['complete'] for r in selection if r['position']['group'] == 'eight')
        scope = '8局面の自己対戦と読み切りの比較' if group == 'eight' else '62局面のベンチマークへの収録状況'
        text = f'''# 要約

この報告書は、41〜50マス空きの局面で、エンジンが選んだ手を、各開始局面の指定手（利用者が石差の調査を指定した手）に含まれる場合だけ採点するための調査の記録である。この報告書の対象は、{scope}である。

初回調査用スクリプト `reports/20261028_1_run.py` は、先に選んだ8局面の22件の指定手について、ニューラルネットワークで石差を予測するエンジン（NNUE版）が1局の黒と白の両方を担当する対局（指定手ごとに1局の自己対戦）の終局石差と、初手をその1手に限定した読み切りの石差を比較した。読み切りは、浅い探索の結果から深い探索の石差を推定して枝刈りをしながら終局まで読む探索である。集計時刻{now}（日本標準時）に、22件の指定手のうち1回目の比較を終えた指定手は{groups['eight']['base_completed']}件で、自己対戦石差と読み切り石差が異なる指定手は{len(eight_m)}件だった。

採点資料の生成器（ソース `src/tools/midgame_best_move/generate.py`）は、{now}（日本標準時）の保存記録を収録規則で判定し、指定手の全件に採用石差がある{len(published)}局面を局面ファイルと詳細ファイルへの収録対象とした。同時刻に、先に選んだ8局面のうち{pending_eight}局面は、収録規則で採用できる2回目の終了記録がないため収録対象にならなかった。同時刻に、54局面の215件の指定手のうち、1回目の比較を終えた指定手は{groups['other54']['base_completed']}件だった。指定手以外の合法手は、この採点の比較範囲に含まれない。

'''
        text += end_value_summary(selection)
        text += f5_extension_text(selection)
        text += '\n# 用語の定義\n'
        text += table(['用語', '定義', '要するに'], TERMS)
        text += '# 詳細\n\n## 目的・出典・対象\n\n' + SOURCE
        text += table(['局面IDの先頭6文字', '指定手の座標', '石損を再判定する15秒比較の選択手'], TARGETS)
        text += '残り54局面には、出典ファイルに登録された候補手が合計215手ある。今回の調査は、その215手の候補手をすべて指定手とする。' + f'{now}（日本標準時）の回答記録によると、' + waiting(root) + '\n\n'
        text += '出力先の局面ファイル `bin/problem/midgame_best_move/midgame_best_move.txt` は、採点用の盤面・手番・採点石差・指定手内最善手を保存する。詳細ファイル `bin/problem/midgame_best_move/midgame_best_move_details.jsonl` は、同じ局面の指定手ごとの採用石差と探索記録を保存する。両ファイルは同じ行順で1行1局面を記録する。手の座標は左から列a〜h、上から行1〜8を表し、a1は左上である。\n\n'
        text += '## 方法\n\n' + METHOD + table(['自己対戦中の空きマス数', '探索深さ', 'MPC設定'], LEVELS) + METHOD_REST.replace('{continuation_record}', continuation_record(root, selection))
        text += '\n## 収録規則\n\n' + PUBLICATION
        text += '\n## 比較件数と追加調査の終了記録\n'
        text += f'次の比較件数表は、{now}（日本標準時）の保存記録を集計した表である。生成器は、自己対戦石差と読み切り石差の両方がある指定手を比較済みと数える。\n'
        text += table(['対象', '自己対戦石差と読み切り石差の比較済み件数 / 対象件数', '2種類の石差が異なる手の件数'], [
            ['先に調べる8局面', f'{groups["eight"]["base_completed"]} / 22', len(eight_m)],
            ['残り54局面', f'{groups["other54"]["base_completed"]} / 215', len(groups['other54']['base_mismatches'])]])
        selected_round2 = [c for c in round2 if group == 'all' or c['group'] == 'eight']
        text += '次の「追加調査の終了記録」表のMは、各終了記録の作成時の補正幅である。この表のM=4石の行は、49マス空きの局面の自己対戦木が、2026年10月28日13時25分の規則変更前に、旧上限の4エンジン時間に達した時点の記録である。継続調査用スクリプトは、同じ自己対戦木を段階1から段階4の規則で続けて調べる。49マス空きの自己対戦木の通算上限は16エンジン時間である。この終了記録表のエンジン時間と、後述の段階ごとの完了記録表の累計エンジン秒数は、同じ自己対戦木の作成開始から、異なる記録時点までに使った時間である。継続調査用スクリプトは、自己対戦木の再開時にも規則変更前からのエンジン時間を通算する。生成器は、新規則の終了記録が保存されるまでは、変更前の終了記録をこの表に表示する。\n'
        text += f'この表が参照する終了記録は、{now}（日本標準時）までに保存された記録である。\n'
        text += table(['局面ID', '指定手', '自己対戦木の石差（石）', '自己対戦木全体の終了状態', '自己対戦木で共有するエンジン時間（秒）', '保存した対局手順数', '記録時のM（石）'], [
            [c['id'], c['move'], c['T'], c['status'], f'{c["engine_seconds"]:.3f}', c['lines'], c['M']] for c in selected_round2])
        text += '各行は、開始局面ごとに1つの自己対戦木に含まれる、各指定手の終了記録を示す。同じ自己対戦木の複数の手に示した時間と対局手順数は再掲であり、手ごとに加算しない。保存した対局手順数は、1回目から取り込んだ指定手ごとの手順と、その後の自己対戦で保存した手順の記録件数である。同じ指定手の1回目の手順は再開時に再取り込みしない。この件数は、ノード数や自己対戦木の全経路数ではない。終了記録のない手について、生成器は実行中の自己対戦木の石差を採用しない。\n'
        text += '初回の自己対戦木の終了記録の保存先は `reports/data_20261028_1/positions/局面ID.done.json` であり、局面IDの部分には16文字の番号が入る。継続調査の終了記録の保存先は、局面別の状態記録 `reports/data_20261028_1/w2/positions/局面ID.json` の一覧項目 `tree_runs` が示す。各終了記録の `status` は終了状態、`values` は指定手の座標ごとの自己対戦木の石差を表す。段階導入後の終了記録そのものの保存先は `reports/data_20261028_1/w13/trees/局面ID.done.json` であり、局面別の状態記録の `tree_runs` は、この保存先への参照を記録する。段階導入後に新しく作る自己対戦木の保存先は、同じフォルダの `局面ID.tree.json` である。既存の自己対戦木の保存先は `reports/data_20261028_1/positions/局面ID.tree.json` のままである。\n'
        text += stage_text(root,selection)
        text += end_value_table(selection)
        text += '\n## 指定手の採用石差と15秒比較の選択手の石損\n'
        text += f'次の表は、{now}（日本標準時）の保存記録から求めた採用石差と石損である。未確定は、収録規則で採用できる記録がないことを表す。\n'
        text += table(['局面ID', '指定手：採用石差（石）', '採点石差（石）', '指定手内最善手', '15秒比較の選択手：石損（石）'], [
            [r['position']['id'], '、'.join(f'{m}:{v if v is not None else "未確定"}' for m, v in r['values'].items()),
             r['score'] if r['complete'] else '未確定', '、'.join(r['best_moves']) or '未確定',
             '、'.join(f'{m}:{v if v is not None else "未確定"}' for m, v in finals.get(r['position']['id'], {}).get('chosen_loss', {}).items()) or '再判定の対象外'] for r in selection if r['cases']])
        text += '生成器は、採点石差から15秒比較の選択手の採用石差を引いて、その選択手の石損を求める。1回目の比較記録がない指定手や、収録規則で採用できる2回目の終了記録がない指定手を含む局面では、生成器は採点石差と選択手の石損を未確定とする。表の0石は、指定手内の採点石差との差が0石という意味である。\n'
        comparisons = []
        comparable = different = 0
        for r in published:
            p = r['position']; refbest = p.get('best_moves') or [p['best_move']]
            covered = set(refbest) <= set(r['values'])
            wrong = any(r['values'][m] < r['score'] for m in refbest) if covered else None
            comparable += covered; different += bool(wrong)
            comparisons.append([p['id'], '、'.join(refbest), '、'.join(r['best_moves']),
                'ある' if wrong else 'ない' if covered else '参照最大手に指定手以外があるため比較しない',
                '、'.join(f'{c["move"]}:参照{c["value"]} / 採用{r["values"].get(c["move"], "指定手外")}' for c in p['candidates'])])
        text += '\n## 参照石差との比較\n\n参照石差最大手は、出典の候補手の参照石差が同じ局面内で最大の手であり、同点も含む。次の表は、元データの読み切りによる参照石差と、今回の収録規則による採用石差を別々に示す。今回の調査は、指定手外の候補手の採用石差を計算していない。その表示は、指定手外の候補手の値が一般に未知であることを意味しない。\n'
        text += table(['局面ID', '参照石差最大手', '指定手内最善手', '参照石差最大手に今回の指定手内最善手一覧から漏れる手があるか', '同じ座標の参照石差 / 採用石差（石）'], comparisons)
        text += f'参照石差が最大で同点の手を全件とも指定手に含む収録対象の{comparable}局面のうち、{now}（日本標準時）の判定で参照石差最大手が今回の指定手内最善手一覧から漏れる局面は{different}局面である。\n'
        text += checks_text(root, now)
        text += f'\n## 収録局面と未収録の理由\n\n次の2表は、{now}（日本標準時）の保存記録に基づく収録判定である。同時刻の収録対象は{len(published)}局面、未収録は{len(selection) - len(published)}局面である。'
        if group == 'all':
            pending_other = sum(not r['complete'] for r in selection if r['position']['group'] == 'other54')
            text += f'未収録の内訳は、先に選んだ8局面のうち{pending_eight}局面と、残り54局面のうち{pending_other}局面である。'
        text += '\n'
        text += table(['収録局面ID', '空きマス数', '採点石差（石）', '指定手内最善手'], [[r['position']['id'], r['position']['empties'], r['score'], '、'.join(r['best_moves'])] for r in published])
        text += table(['未収録局面ID', '空きマス数', '採用石差が欠ける理由'], [[r['position']['id'], r['position']['empties'], missing_reason(r)] for r in selection if not r['complete']])
        text += '\n## 採点方法と制約\n\n' + USAGE
        sidecar = target.replace('.md', '_search_tables.md')
        text += f'\n## 探索別の記録と再生成\n\n1回目の手別の石差、過去の探索との比較、自己対戦木ごとの誤差分布、自己対戦とPVの分岐は、[探索別の表](data_20261028_1/{sidecar}) に記載する。元の探索記録は、実験記録フォルダ `reports/data_20261028_1/` に保持している。\n\n'
        text += files_text()
        text += state_text()
        text = position_text(text, [r['position'] for r in resolved])
        atomic_write_text(root / 'reports' / target, text)
        atomic_write_text(data / sidecar, position_text(search_tables(selection, history, prior_searches, now), [r['position'] for r in resolved]))


def end_value_entries(selection):
    return [(r['position'], move, d) for r in selection
        for move, d in r['decisions'].items() if d['method'] == 'round2_tree_end_value']


def end_value_summary(selection):
    entries = end_value_entries(selection)
    differences = [(p, move, d) for p, move, d in entries if d['stage_end_differs']]
    text = ('終了時の石差は、自己対戦木の調査を終了した時点の、指定手ごとの自己対戦木の石差である。'
        f'生成器が、この報告書の対象の指定手のうち終了時の石差を採用した件数は、{len(entries)}件である。'
        f'この{len(entries)}件のうち、最後のFINAL段階の石差と終了時の石差が異なる指定手は{len(differences)}件である。\n\n')
    for p, move, d in differences:
        text += (f'- 盤面と手番 `{p["board"]} {p["turn"]}` の指定手{move}では、'
            f'最後にFINALになった段階{d["last_final_stage"]["stage"]}の石差は{d["last_final_stage_value"]}石、'
            f'採用した終了時の石差は{d["end_value"]}石である。\n')
    return text + ('\n' if differences else '')


def end_value_table(selection):
    entries = end_value_entries(selection)
    text = '\n## 終了時の石差を採用した指定手\n\n'
    text += ('次の表は、この報告書の対象で、終了時の石差を採用した指定手を1件も省かず示す。'
        '最後のFINAL段階は、自己対戦木の調査終了までにFINALになった段階のうち、段階番号が最大の段階である。'
        '石差の基準は、指定手を指す前の開始局面の手番側である。\n')
    text += table(['盤面と手番', '指定手', '最後のFINAL段階（M・Sの単位は石）',
        '最後のFINAL段階の石差（石）', '採用した終了時の石差（石）', '両石差は異なるか'], [
        [p['board']+' '+p['turn'], move,
         f'段階{d["last_final_stage"]["stage"]}（M={d["last_final_stage"]["M"]}、S={d["last_final_stage"]["S"]}）',
         d['last_final_stage_value'], d['end_value'], '異なる' if d['stage_end_differs'] else '等しい']
        for p, move, d in entries])
    if not entries:
        text += '生成器がこの報告書の集計に使った終了記録には、終了時の石差を採用する条件を満たす指定手がない。\n'
    return text


def stage_text(root,selection):
    text='\n## 段階ごとの完了記録\n\n'
    text+='自己対戦木作成プログラムは、段階1（M=1石、S=2石）、段階2（M=2石、S=2石）、段階3（M=2石、S=3石）、段階4（M=3石、S=3石）を、この順に実行する。Mは見込み値の過小評価に備える補正幅、Sは累積石損の上限である。次の表は、報告書の集計時に保存されていた自己対戦木の段階記録を示す。生成器は、自己対戦木の段階4がFINALなら、その指定手の段階4の石差を採用石差とする。生成器は、終了記録がある自己対戦木について、段階4がFINALではなく、段階1〜段階3の少なくとも1段階がFINALで、その自己対戦木の累計エンジン秒数が通算上限 `cap_seconds` 以上の場合、その指定手の終了時の石差を採用石差とする。\n'
    rows=[]; states=[]
    for r in selection:
        p=r['position']; data=root/'reports/data_20261028_1'
        paths=[data/f'positions/{p["id"]}.tree.json',data/f'w2/trees/{p["id"]}.tree.json',
            data/f'w13/trees/{p["id"]}.tree.json']
        existing=[path for path in paths if path.exists()]
        if len(existing)>1: raise RuntimeError('multiple saved tree files for stage report')
        if not existing: continue
        saved=read_json(existing[0])
        if 'staged_rule' not in saved: continue
        stages=saved['stages']
        states.append([p['board']+' '+p['turn'],saved['status'],saved['current_stage'],
            '、'.join('段階'+str(s['stage']) for s in stages) or '完了した段階なし'])
        for s in stages:
            rows.append([p['board']+' '+p['turn'],'段階'+str(s['stage']),s['M'],s['S'],
                '、'.join(f'{m}:{v}' for m,v in s['values'].items()),f'{s["engine_seconds"]:.3f}',
                s['lines'],s['nodes'],s['at']])
    text+=table(['盤面と手番','自己対戦木全体の状態','現在の段階番号','追加対象がなくなり完了した段階の一覧'],states)
    text+=table(['盤面と手番','完了した段階','M（石）','S（石）','指定手：自己対戦木の石差（石）',
        '木の作成開始以降の累計エンジン秒数','保存した対局手順数','ノード数','段階完了の記録日時'],rows)
    text+='自己対戦木の状態の一覧項目 `stages` は、完了した段階だけを保存する。完了した段階がない自己対戦木では、一覧は空である。段階の石差は、その段階の完了時に保存した石差であり、後の段階で変わる場合がある。表の累計時間・対局手順数・ノード数は、各段階の完了時点の自己対戦木全体の数値であり、読者は段階間で加算しない。UNFINISHEDは、段階4がFINALではない自己対戦木の調査終了状態である。終了記録が項目 `extension.status` に `completed` を保存している場合、UNFINISHEDは、利用者が承認した f5 の延長調査の終了を表す。終了記録がその項目に `completed` を保存していない場合、UNFINISHEDは、通算上限に達した終了を表す。RUNNINGは、自己対戦木全体の調査が計算中であることを表す状態である。\n'
    return text


def missing_reason(r):
    reasons = []
    if not r['round1'].get('complete'):
        reasons.append('1回目の自己対戦石差と読み切り石差の比較が未完了')
    for move in r['position']['verification_moves']:
        d = r['decisions'].get(move)
        if d is None:
            reasons.append(move + 'の自己対戦石差・読み切り石差の比較記録なし')
        elif d['value'] is None:
            reasons.append(move + ('の自己対戦木が上限時間で終了したが、終了時の石差を採用する条件を満たさない' if d['method'] == 'tree_UNFINISHED' else 'の自己対戦木の終了記録なし'))
    return '、'.join(reasons)


def checks_text(root, now):
    data = root / 'reports/data_20261028_1'
    logic = read_json(data / 'w11/checks/logic.json', {})
    real = read_json(data / 'w11/checks/real.json', {})
    done = read_json(data / 'w11/checks/DONE.json', {})
    times = read_json(data / 'w2/time_totals.json', {})
    total = logic.get('total_moves', 0)
    text = '\n## 段階導入前の規則の検査と実行条件\n\n'
    text += '段階導入前のM=3石・S=3石の規則の検査用スクリプトのソースは `reports/20261028_1_w11_checks.py` である。検査記録フォルダ `reports/data_20261028_1/w11/checks/` の `unit.json` は、合流・同点・パス・未知の石差を含む累積石損の検査を記録する。`logic.json` は16〜20マス空き20局面の検査、`real.json` は既知の完全読み石差を持つ34マス空き5局面の検査、`DONE.json` は検査終了と実装内容の識別値を記録する。\n\n'
    if done.get('status') == 'passed':
        text += f'{done.get("at", now)}（日本標準時）の合格記録によると、検査用スクリプトは、16〜20マス空き20局面で、レベル5、完全読み境界（手順がこの空きマス数以下の局面に達したら、自己対戦を続けず完全読みする切り替えの上限）を開始局面の空きマス数から4を引いた数とした。M=64石・S=64石では、全合法手、合計{total}手の自己対戦木の石差が、保存済みの独立した完全読みの石差と等しかった。M=3石・S=3石では、同じ{total}手中{logic.get("M3_S3_matches", 0)}手で両石差が等しかった。\n\n'
        text += f'同じ合格記録によると、検査用スクリプトは34マス空きの検査を、レベル30、完全読み境界30マス、M=3石・S=3石で行った。自己対戦木の石差は5局面中{sum(r.get("matches", False) for r in real.get("positions", []))}局面で既知の完全読み石差と等しかった。検査用スクリプトは、不一致があってもMとSを変更しない。\n\n'
        text += table(['盤面と手番', '指定手', '既知の完全読み石差（石）', 'M=3・S=3の自己対戦木の石差（石）'], [[r['board']+' '+r['turn'], '、'.join(r['requested_moves']), r['expected'], r['actual']] for r in real['positions']])
    else:
        text += f'{now}（日本標準時）に段階導入前の規則の検査合格記録がない。\n\n'
    text += 'NNUE版は28スレッド・hash 28、パターン版は28スレッド・hash 27である。実行ファイルと盤面評価用データの作成記録は `reports/data_20261028_1/build/manifest.json` に保存している。エンジンの保存ソースの版は `8cb28209802c48783c8be6a4b61feafd15ece7af` であり、この規則変更ではエンジンを再ビルドしていない。\n\n'
    text += f'時間集計ファイルの記録時刻{times.get("at", "記録なし")}で、応答を受け取った探索と応答前に中断した探索のエンジン時間の合計は{times.get("engine_seconds", 0):.3f}秒である。この合計は1回目・2回目・検査を含み、以前の実験から取り込んだ探索記録の応答の再利用と実行中の未記録時間を含まない。集計時刻と内訳は、時間集計ファイル `reports/data_20261028_1/w2/time_totals.json` に保存している。\n'
    return text


def position_text(text, positions):
    """Use explicit boards in prose and tables; machine IDs remain in JSON."""
    for p in positions:
        for token in (p['id'], p['id'][:6]):
            pattern = r'(?<![A-Za-z0-9_/])`?' + re.escape(token) + r'`?(?![A-Za-z0-9_.])'
            text = re.sub(pattern, lambda m: '`'+p['board']+' '+p['turn']+'`', text)
    text = text.replace('局面IDの先頭6文字', '盤面と手番').replace('未収録局面ID', '未収録局面の盤面と手番').replace('収録局面ID', '収録局面の盤面と手番')
    text = text.replace('| 局面ID |', '| 盤面と手番 |').replace('### 局面ID `', '### 盤面と手番 `')
    return text


def files_text():
    return '''局面ファイルは、64文字の盤面、手番、採点石差、指定手内最善手の座標一覧を空白区切りで記録する。盤面の並びはa1、b1、…、h1、a2、…、h8であり、`X` は黒、`O` は白、`-` は空きである。手番の `X` は黒、`O` は白である。生成器は、指定手内最善手の座標をカンマで区切り、列a〜h、同じ列では行1〜8の順に並べる。局面の行順は空きマス数の降順、同数なら16文字の局面IDの辞書順である。

詳細ファイルの項目は次のとおりである。表記の点は項目内の項目、`[]` は一覧の各要素を表す。
''' + table(['項目名', '内容'], [
    ['`id`、`board`、`turn`、`empties`', '局面ID、盤面、手番、空きマス数。'],
    ['`score`、`best_moves`、`test_case_moves`', '採点石差、指定手内最善手の座標一覧、指定手の座標一覧。'],
    ['`best_move_scope`', '指定手内最善手の比較範囲が指定手だけであることを記録する。'],
    ['`sources`、`eval_stick_candidates`', '出典と内容の識別値、および出典の候補手ごとの参照石差と探索設定。'],
    ['`checked_moves[].move`、`checked_moves[].final_value`', '指定手の座標と採用石差。'],
    ['`checked_moves[].decided_by`', '`round1_agreement` は自己対戦石差と読み切り石差が等しい手の読み切り石差の採用、`round2_tree_FINAL` はFINALの自己対戦木の石差の採用を表す。'],
    ['`checked_moves[].round1.S1`、`checked_moves[].round1.V1`', '自己対戦石差と読み切り石差の数値。'],
    ['`checked_moves[].S1`、`checked_moves[].V1`', '自己対戦と読み切りの記録全体。直前の行の数値項目とは異なる。'],
    ['`checked_moves[].round2`', 'その手の採用石差の根拠となる自己対戦木の終了記録。`values` は指定手の座標ごとの自己対戦木の石差を表す。1回目の一致だけで採用した手は、記録なしを表す `null` になる。'],
    ['`checked_moves[].round2.stages`、`tree_stages`', '前者はその手の自己対戦木で完了した段階の一覧、後者は同じ局面の段階導入後の自己対戦木の終了記録をまとめた一覧である。各段階の `stage` は段階番号、`M` と `S` は補正幅と累積石損上限、`values` は各指定手の石差、`engine_seconds` は木の作成開始以降の累計エンジン秒数、`lines` は保存した対局手順数、`nodes` はノード数、`at` は記録日時を表す。生成器は、段階1〜段階3の完了時の石差を採用石差の根拠として使わない。生成器は、終了時の石差を採用石差とする場合、段階1〜段階3の完了時の石差を代用しない。'],
    ['`checked_moves[].last_final_stage`、`last_final_stage_value`、`end_value`、`engine_seconds`、`stage_end_differs`', '終了時の石差を採用した指定手だけに付ける記録である。`last_final_stage` は最後にFINALになった段階の番号 `stage`・補正幅 `M`・累積石損上限 `S` を、`last_final_stage_value` はその段階の石差を、`end_value` は採用した終了時の石差を、`engine_seconds` は木の作成開始以降の累計エンジン秒数を表す。`stage_end_differs` は、その段階の石差と終了時の石差が異なる場合に `true`（異なる）、等しい場合に `false`（等しい）となる。'],
    ['`checked_moves[].recorded_searches`', '日付が2026年10月27日以上の実験記録フォルダにある、同じ盤面・手番・指定手の終局までの探索記録。生成器はこれらを今回の石差と比較するために取り出す。該当記録がない場合は空の一覧を保存し、収録条件には使わない。'],
    ['`checked_moves[].eval_stick_reference`', '同じ手の出典の参照石差と探索設定。'],
    ['`settings`、`dates`', '実行ファイル・盤面評価用データの識別値と探索条件、および1回目と各自己対戦木の開始終了日時。'],
]) + '''比較記録ファイル `reports/data_20261028_1/cases.jsonl` の数値項目 `T` は、指定手を指す前の開始局面の手番側から見た、その指定手の自己対戦木の石差を表す。`T` は、同じ局面ID・手の `checked_moves[].round2.values[手の座標]` と対応する。

利用者は、リポジトリ直下で `python src/tools/midgame_best_move/generate.py --documents-only` を実行すると、保存記録と既存の過去探索索引から2つの報告書と探索別の表だけを再生成できる。通常の `python src/tools/midgame_best_move/generate.py` は、局面ファイル・詳細ファイル・ベンチマーク説明書 `bin/problem/midgame_best_move/README.md` と比較記録も再生成する。どちらの生成処理もエンジン探索を起動しない。

実験再開用のバッチファイル `reports/data_20261028_1/resume.bat` は、保存した実験記録から調査を続ける。初回調査用スクリプトは、1回目の完了局面の記録を保持し、未完了局面を自己対戦から再実行する。自己対戦木作成プログラムは、2回目の再開時に保存済みの自己対戦木と探索記録を引き継ぐ。
'''


def state_text():
    return '''\n## 工程と利用者の回答を記録するファイル

以下の保存先は、実験記録フォルダ `reports/data_20261028_1/` からの相対パスである。延長調査用スクリプトは、記載した条件で各ファイルを保存または参照する。

- 8局面の工程終了記録 `EIGHT_DONE.json` は、8局面22件の1回目を終え、8局面の自己対戦木の調査と f5 の延長調査がいずれも停止したことを記すファイルである。延長調査用スクリプトは、f5 の延長調査が停止した後に、このファイルを `reports/data_20261028_1/EIGHT_DONE.json` へ保存する。生成器は、この工程終了後も、各指定手に収録規則による採用石差がある場合だけ、その局面を収録する。
- `w2/APPROVED_54.json` は、残り54局面の計算開始を利用者が指示した記録である。延長調査用スクリプトは、この記録がある場合だけ54局面の計算を始める。
- `w2/DECLINED_54.json` は、残り54局面を計算しないという利用者の回答の記録である。延長調査用スクリプトは、この場合に8局面の比較報告書 `reports/20261028_1_yomikiri_selfplay_check.md` と62局面の収録状況報告書 `reports/20261028_2_midgame_best_move_benchmark.md` を再生成して終了する。
- `ROUND1_54_DONE.json` は、開始指示を受けた54局面215手の1回目が終了した記録である。
- `DONE.json` は、8局面の工程と、利用者の回答に応じて計算または計算の見送りを行う54局面の工程を終了した記録である。

延長調査用スクリプトは、8局面の工程終了後に54局面を計算するか、計算しないかについて利用者の回答を待つ間、探索せず、30分ごとに待機中という状態を進捗記録 `reports/data_20261028_1/progress.md` に追記する。
'''


def search_tables(selection, history, prior_searches, now):
    text = '# 探索別の記録\n\nこの文書は、調査報告書から分離した手別の数値表である。集計時刻は' + now + 'である。\n\n'
    text += '局面IDは盤面と手番に付けた16文字の識別番号である。V1は初手を指定手に限定した読み切りの石差、S1は同じ手を初手とする自己対戦1局の終局石差であり、両方とも指定手を指す前の開始局面の手番側を基準とする。NNUE版は学習したニューラルネットワークで評価するエンジン、パターン版は石の配置パターンで評価するエンジンである。MPCは浅い探索の結果から深い探索を推定して枝刈りをする方法であり、百分率はその慎重さの設定名である。\n\n## 1回目の各指定手\n'
    def prior(p, c):
        rows = [x for x in prior_searches(p, c['move'], history) if '20261027' in x['source']]
        return '、'.join(f'{"NNUE版" if x["engine"] == "nnue" else "パターン版"}/MPC {x["probability"]}%/{x["value"]}石' for x in rows) or '比較条件に合う保存記録なし'
    text += '過去探索の列は、保存先の日付が2026年10月27日の実験記録から、同じ開始局面・手について取り出した終局までの探索を示す。比較条件に合う保存記録がない表示は、記録喪失を意味しない。\n'
    text += table(['局面ID', '指定手', '読み切り石差V1（石）', '自己対戦石差S1（石）', 'S1からV1を引いた石数', 'S1とV1は等しいか', '2026年10月27日分の過去探索'], [
        [r['position']['id'], c['move'], c['V1'], c['S1'], c['S1'] - c['V1'], '等しい' if c['S1'] == c['V1'] else '異なる', prior(r['position'], c)] for r in selection for c in r['cases']])
    text += '\n## 自己対戦木ごとの誤差分布\n\n自己対戦木は、複数の対局手順を保存して末端の完全読みから石差を逆算する構造である。完全読みはMPC 100%で終局まで読む探索である。誤差は、途中手の保存手順から逆算した石差から、その手を選んだ探索の予測石差（見込み値）を引いた値である。両方の石差の基準は、途中の手を指す前の手番側である。Mは追加手順の判定に使う補正幅である。観測は、ノード・探索記録の識別値・手の3項目の組ごとに重複を除く。生成器は、自己対戦木の終了記録がある場合だけ、その記録の分布を掲載する。規則変更前の終了記録には当時のMを表示する。現在の規則ではMとSを4段階で変更するが、自己対戦木作成プログラムは分布を段階の変更にも終了判定にも使わない。\n'
    for r in selection:
        for t in r['tree_runs']:
            dist = t.get('error_distribution', {})
            text += f'\n### 局面ID `{r["position"]["id"]}` の自己対戦木の終了記録\n\n終了状態は `{t["status"]}`、Mは{t["M"]}石、観測総数は{dist.get("count", 0)}件、誤差がMを厳密に超える観測は{dist.get("exceed_M", 0)}件である。`FINAL` は余裕・M・Sの3条件による追加対象がない終了、UNFINISHEDは、段階4がFINALではない自己対戦木の調査終了状態である。終了記録が項目 `extension.status` に `completed` を保存している場合、UNFINISHEDは、利用者が承認した f5 の延長調査の終了を表す。終了記録がその項目に `completed` を保存していない場合、UNFINISHEDは、通算上限に達した終了を表す。\n'
            text += table(['空きマス数帯', '観測件数', '最小誤差（石）', '最大誤差（石）', '誤差がMを超える件数', '絶対誤差がMを超える件数', '誤差（石）：件数'], [
                [band, b.get('count'), b.get('min'), b.get('max'), b.get('exceed_M'), b.get('absolute_exceed_M'), json.dumps(b.get('histogram', {}), ensure_ascii=False)] for band, b in dist.get('bands', {}).items()])
    text += '\n## 自己対戦手順と読み切り後のPVの最初の分岐\n\nPVは、読み切り後の置換表から復元できた範囲の手順である。置換表は探索済みの石差・深さなどを保存して再利用する表である。手順位置は、指定手を置く位置を0として数える。次の表の探索情報は、保存された自己対戦手順の分岐前後の情報であり、PV側の探索情報ではない。探索深さ、MPC設定、置換表の内容が異なるため、読者はこの手順差だけから石差の相違の原因を特定できない。\n'
    for r in selection:
        for c in r['cases']:
            if c['S1'] == c['V1']:
                continue
            d = c.get('divergence', {})
            pos = d.get('first_divergence_ply')
            text += f'\n### 局面ID `{r["position"]["id"]}` の指定手{c["move"]}による比較\n\n最初の分岐位置は{pos if pos is not None else "保存範囲では不明"}、その位置の自己対戦の手は{d.get("selfplay_move", "未観測")}、PVの手は{d.get("pv_move", "未観測")}である。S1からV1を引いた石数は{c["S1"] - c["V1"]:+d}石である。\n'
            text += table(['手順位置', '空きマス数', '手番（Xは黒、Oは白）', '手', 'その手番側の見込み値（石）', '探索深さ', 'MPC設定（%）', '探索の経過秒数'], [
                [v['ply'], v['empties'], v['turn'], v['move'], v['value'], v['depth'], v['mpc'], v['seconds']] for v in d.get('around', [])])
    return text
