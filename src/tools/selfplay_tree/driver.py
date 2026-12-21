"""Durable negamax DAG, sequential cached engines, and expansion policy.

All moves stored in a node use that node's canonical orientation. Edges always
change the side to move, including forced passes, so backup always negates.
"""
from pathlib import Path
import ctypes
import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src/tools/eval_stick'))
from common import (EngineLock, append_json, canonical, coord, digest, json_lines,
                    legal, play, read_json, square, stamp, transform_move)
from engine import OwnedJob

STAGES = ((1, 2), (2, 2), (2, 3), (3, 3))


def atomic_write_text(path,text):
    """Windows readers can briefly deny replace; keep the previous valid file.

    Unique temporaries also prevent unrelated writers from sharing one .tmp.
    Retry only sharing/access conflicts, with a bounded ten-second wait.
    """
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(text,encoding='utf-8')
    for attempt in range(100):
        try:
            tmp.replace(path); return
        except OSError as exc:
            if getattr(exc,'winerror',None) not in (5,32,33) or attempt==99: raise
            time.sleep(min(.1,.005*(attempt+1)))


def write_json(path,value):
    atomic_write_text(path,json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def memory():
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(s,ctypes.c_ulonglong) for s in
            ('total_physical','free_physical','total_page','free_page','total_virtual','free_virtual','extended')]
    rec=Status(); rec.length=ctypes.sizeof(rec)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(rec)):
        raise ctypes.WinError()
    return {name:getattr(rec,name) for name in ('load','total_physical','free_physical')}


def node_key(board,turn):
    board,turn,sym=canonical(board,turn)
    return hashlib.sha256((board+' '+turn).encode()).hexdigest()[:24],board,turn,sym


def terminal_score(board,turn):
    other='O' if turn=='X' else 'X'
    diff=board.count(turn)-board.count(other)
    # Egaroucid awards unfilled squares to the winner at a double pass.
    return diff + (board.count('-') if diff>0 else -board.count('-') if diff<0 else 0)


def eligible(value,estimate,d,margin,budget):
    return value is not None and value-estimate<=margin and d<=budget


def slack_eligible(value, estimate, rise, margin):
    return value is not None and math.isfinite(rise) and estimate + margin >= value + rise


def search_records(path):
    """Preserve a torn last append, then resume from every complete record."""
    path=Path(path)
    if not path.exists(): return []
    raw=path.read_bytes(); lines=raw.splitlines(keepends=True); records=[]
    for index,line in enumerate(lines):
        if not line.strip(): continue
        try: records.append(json.loads(line))
        except (ValueError,UnicodeDecodeError):
            if index!=len(lines)-1: raise RuntimeError('Search journal corruption before final record')
            archive=path.with_name(path.name+'.incomplete_'+uuid.uuid4().hex)
            archive.write_bytes(line)
            atomic_write_text(path,b''.join(lines[:index]).decode('utf-8'))
            append_json(path.parent/'journal_recovery.jsonl',{'at':stamp(),'archive':str(archive),'complete_records':len(records)})
            break
    else:
        if raw and not raw.endswith(b'\n'):
            with path.open('ab') as stream: stream.write(b'\n'); stream.flush(); os.fsync(stream.fileno())
    return records


class Engine:
    def __init__(self,path,resources,data,threads,hash_bits):
        self.tag=0; self.process=None; self.job=None
        raw=data/'raw'/('helper_'+uuid.uuid4().hex+'.log'); raw.parent.mkdir(parents=True,exist_ok=True)
        self.raw=str(raw); self.log=raw.open('w',encoding='utf-8')
        self.command=[str(path),str(threads),str(resources),str(hash_bits)]
        self.process=subprocess.Popen(self.command,cwd=resources.parent,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        try:
            self.job=OwnedJob(self.process); self.queue=queue.Queue()
            def reader():
                for line in self.process.stdout: self.queue.put(line.strip())
                self.queue.put(None)
            threading.Thread(target=reader,daemon=True).start()
            if self.queue.get(timeout=180)!='READY': raise RuntimeError('Initialization failed: '+self.raw)
        except BaseException:
            self.close(); raise

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            if self.process.stdin: self.process.stdin.close()
            if self.process.stdout: self.process.stdout.close()
        if self.job: self.job.close(); self.job=None
        self.log.close()

    def request(self,operation,timeout,data,metadata):
        self.tag+=1; start=time.monotonic()
        rec={'tag':self.tag,'operation':operation,'pid':self.process.pid,'parent_pid':os.getpid(),
             'command':self.command,'raw':self.raw,'started':stamp(),**metadata}
        write_json(data/'active.json',rec)
        self.log.write('\n# '+json.dumps(rec,ensure_ascii=False)+'\n'); self.log.flush()
        self.process.stdin.write(f'{self.tag} {operation}\n'); self.process.stdin.flush()
        next_heartbeat=start+60
        try:
            while True:
                elapsed=time.monotonic()-start
                if elapsed>=timeout: raise TimeoutError('engine time budget exhausted')
                if (data/'stop_requested.txt').exists(): raise InterruptedError('stop requested')
                try: line=self.queue.get(timeout=min(1,max(.001,timeout-elapsed)))
                except queue.Empty:
                    if time.monotonic()>=next_heartbeat:
                        write_json(data/'active.json',{**rec,'elapsed_seconds':elapsed,'updated':stamp()})
                        next_heartbeat=time.monotonic()+60
                    continue
                if line is None: raise RuntimeError('Helper exited: '+self.raw)
                result=json.loads(line)
                if result['tag']!=self.tag: raise RuntimeError('protocol tag mismatch')
                self.log.write('# response '+line+'\n'); self.log.flush()
                result.update(wall_seconds=time.monotonic()-start,raw=self.raw,pid=self.process.pid,
                              command=self.command,operation=operation,finished=stamp())
                write_json(data/'active.json',{'idle':True,'pid':self.process.pid,'scope':metadata.get('scope'),
                                             'last':result,'updated':stamp()})
                return result
        except BaseException:
            self.close(); raise


class Session:
    def __init__(self,manifest,data,threads=28,nnue_hash=28,pattern_hash=27,note=None):
        self.manifest=manifest; self.data=Path(data); self.data.mkdir(parents=True,exist_ok=True)
        self.threads=threads; self.hashes={'nnue':nnue_hash,'pattern':pattern_hash}
        self.engines={}; self.scope=None; self.cap=None; self.note=note or (lambda x:None)
        self.records=search_records(self.data/'searches.jsonl')
        self.cache={r['key']:r for r in self.records if r.get('status')=='ok'}
        # A controller killed mid-request still spent that engine time. Count it
        # once on restart; its never-completed value is never cached as a result.
        pending=read_json(self.data/'pending_search.json')
        if pending and not pending.get('resolved') and pending['key'] not in self.cache:
            active=read_json(self.data/'active.json',{})
            last=active.get('last',{})
            if active.get('idle') and last.get('operation')==pending.get('operation') and last.get('finished','')>=pending['started']:
                recovered={**pending,'status':'ok','result':last,'value':last.get('value'),
                    'best_move':last.get('move'),'depth_reached':last.get('depth'),'mpc':last.get('probability'),
                    'nodes':last.get('nodes',0),'engine_seconds':last.get('time_ms',0)/1000,'finished':last['finished']}
                append_json(self.data/'searches.jsonl',recovered); self.records.append(recovered); self.cache[pending['key']]=recovered
            else:
                elapsed=active.get('elapsed_seconds',0) if active.get('key')==pending['key'] else 0
                from datetime import datetime
                elapsed=max(elapsed,(datetime.fromisoformat(stamp())-datetime.fromisoformat(pending['started'])).total_seconds())
                aborted={**pending,'status':'interrupted','engine_seconds':elapsed,'finished':stamp(),
                         'seconds_kind':'conservative wall-clock upper bound, including restart delay'}
                append_json(self.data/'searches.jsonl',aborted); self.records.append(aborted)
        write_json(self.data/'pending_search.json',{'resolved':True,'at':stamp()})

    def set_scope(self,scope,cap=28800):
        if self.scope!=scope:
            for engine in self.engines.values(): engine.request('clear',180,self.data,{'scope':scope,'phase':'clear'})
        self.scope=scope; self.cap=cap

    def seconds(self,scope=None):
        return sum(r.get('engine_seconds',0) for r in self.records if r.get('scope')==(scope or self.scope))

    def remaining(self):
        return math.inf if self.cap is None else max(0,self.cap-self.seconds())

    def connect(self,name):
        if name in self.engines: return self.engines[name]
        bits=self.hashes[name]; mem=memory()
        required=int((2**bits)*36*1.15+512*1024**2)
        append_json(self.data/'memory.jsonl',{'at':stamp(),'engine':name,'hash':bits,**mem,'required':required})
        if mem['free_physical']<required: raise RuntimeError(f'Insufficient physical memory for {name} hash {bits}: {mem}')
        self.note(f'{name} を {self.threads}スレッド・hash {bits} で起動。空き物理メモリ {mem["free_physical"]/1024**3:.2f} GiB。')
        path=Path(self.manifest['builds'][name].get('path',
            str(Path(self.manifest['resource_manifest_base'])/f'tree_helper_{name}.exe')))
        if digest(path)!=self.manifest['builds'][name]['sha256']: raise RuntimeError('binary SHA-256 mismatch')
        helper=Engine(path,Path(self.manifest['resources_directory']),self.data,self.threads,bits)
        self.engines[name]=helper
        helper.request('clear',180,self.data,{'scope':self.scope,'phase':'clear'})
        return helper

    def query(self,name,board,turn,op='level',level=30,moves=None,depth=None,probability=None,phase='search',timeout=None,fresh=False):
        _,cb,ct,sym=node_key(board,turn)
        cmoves=None if moves is None else sorted(transform_move(m,sym) for m in moves)
        mask='all' if cmoves is None else format(sum(1<<(63-square(m)) for m in cmoves),'x')
        settings={'engine':name,'engine_sha256':self.manifest['builds'][name]['sha256'],
            'resources':self.manifest['resources'],'threads':self.threads,'hash':self.hashes[name],
            'board':cb,'turn':ct,'op':op,'level':level if op=='level' else None,
            'depth':depth,'probability':probability,'allowed_moves':cmoves,
            'excluded_moves':sorted(set(legal(cb,ct))-set(cmoves)) if cmoves is not None else []}
        key=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
        # Fresh games have a unique scope; searches are reusable only to resume
        # this same game, never from another game or an imported tree cache.
        if fresh: key=hashlib.sha256((key+'|fresh|'+str(self.scope)+'|'+phase).encode()).hexdigest()
        if key in self.cache: return self.cache[key]
        remaining=self.remaining()
        if remaining<=0: raise TimeoutError('position engine-time cap reached')
        helper=self.connect(name)
        if op in ('exact','eval'): operation=f'{op} {cb} {ct}'
        elif op=='level': operation=f'level {level} {cb} {ct} {mask}'
        elif op in ('depth','root'): operation=f'{op} {depth} {probability} {cb} {ct} {mask}'
        else: raise ValueError(op)
        limit=min(remaining,timeout if timeout is not None else remaining)
        if math.isinf(limit): limit=86400*30
        pending={**settings,'key':key,'scope':self.scope,'phase':phase,'started':stamp(),'operation':operation}
        write_json(self.data/'pending_search.json',pending)
        begin=time.monotonic()
        try:
            result=helper.request(operation,limit,self.data,{'key':key,'scope':self.scope,'phase':phase,'board':cb,'turn':ct})
            if op=='exact' and (not result['end'] or result['probability']!=100): raise RuntimeError('not exact')
            if result.get('move') not in (None,'pa','end'):
                permitted=legal(cb,ct) if cmoves is None else cmoves
                if result['move'] not in permitted: raise RuntimeError('illegal/restricted move returned')
            record={**pending,'status':'ok','result':result,'value':result.get('value'),
                'best_move':result.get('move'),'depth_reached':result.get('depth'),
                'mpc':result.get('probability'),'nodes':result.get('nodes',0),
                'engine_seconds':result.get('time_ms',0)/1000,'finished':stamp()}
        except BaseException as exc:
            record={**pending,'status':'timeout' if isinstance(exc,TimeoutError) else 'error',
                'error':str(exc),'engine_seconds':time.monotonic()-begin,'finished':stamp()}
            append_json(self.data/'searches.jsonl',record); self.records.append(record)
            write_json(self.data/'pending_search.json',{'resolved':True,'at':stamp()})
            self.close(); raise
        append_json(self.data/'searches.jsonl',record); self.records.append(record); self.cache[key]=record
        write_json(self.data/'pending_search.json',{'resolved':True,'at':stamp()})
        return record

    def close(self):
        for helper in self.engines.values(): helper.close()
        self.engines={}


class Tree:
    VERSION=3
    def __init__(self,path,position,parameters,session,exhaustive=False):
        self.path=Path(path); self.session=session; self.params=dict(parameters); self.exhaustive=exhaustive
        self.state=read_json(path)
        if self.state:
            if self.state['version']!=self.VERSION: raise RuntimeError('tree version mismatch')
            previous=self.state['position']
            same=lambda p:{k:v for k,v in p.items() if k!='verification_moves'}
            if same(previous)!=same(position) or not set(previous['verification_moves'])<=set(position['verification_moves']):
                raise RuntimeError('tree input mismatch (only requested-move additions are permitted)')
            if previous!=position:
                self.state.setdefault('requested_move_extensions',[]).append({'at':stamp(),
                    'before':previous['verification_moves'],'after':position['verification_moves']})
                self.state['position']=dict(position)
            old=self.state['parameters']
            if old['E']!=parameters['E'] or old['L']!=parameters['L']: raise RuntimeError('E/L change requires a separate tree')
            self.state['parameters']=dict(parameters)
        else:
            self.state={'version':self.VERSION,'position':position,'parameters':dict(parameters),'nodes':{},
                        'observations':[],'lines':[],'status':'RUNNING','started':stamp()}
        self.nodes=self.state['nodes']
        root=self.get(position['board'],position['turn']); self.root=root['key']
        self.state['root']=self.root
        _,_,_,sym=node_key(position['board'],position['turn'])
        self.candidates={m:transform_move(m,sym) for m in position['verification_moves']}
        self.save()

    def save(self):
        self.state['updated']=stamp(); write_json(self.path,self.state)

    def get(self,board,turn):
        key,board,turn,_=node_key(board,turn)
        if key not in self.nodes:
            self.nodes[key]={'key':key,'board':board,'turn':turn,'empties':board.count('-'),
                'edges':{},'value':None,'terminal':False,'leaves':[],'leaf_signature':None,'opinions':{}}
            self.save()
        return self.nodes[key]

    def child(self,node,move):
        if move in node['edges']: return self.nodes[node['edges'][move]]
        if move=='pa':
            assert not legal(node['board'],node['turn'])
            board,turn=node['board'],'O' if node['turn']=='X' else 'X'
            assert legal(board,turn)
        else: board,turn=play(node['board'],node['turn'],move)
        child=self.get(board,turn); node['edges'][move]=child['key']; self.save()
        return child

    def observe(self,node,rec,kind,move=None):
        identity=(node['key'],rec['key'],kind)
        if not any((o['node'],o['search_key'],o['kind'])==identity for o in self.state['observations']):
            self.state['observations'].append({'node':node['key'],'search_key':rec['key'],'estimate':rec['value'],
                'kind':kind,'move':move,'empties':node['empties']}); self.save()

    def line(self,node):
        start=time.monotonic(); before=self.session.seconds(); walked=[]
        while True:
            if node['terminal']: break
            moves=legal(node['board'],node['turn'])
            if not moves and not legal(node['board'],'O' if node['turn']=='X' else 'X'):
                node.update(terminal=True,value=terminal_score(node['board'],node['turn']),exact_move='end'); self.save(); break
            if node['empties']<=self.params['E']:
                rec=self.session.query('nnue',node['board'],node['turn'],'exact',phase='exact_boundary')
                node.update(terminal=True,value=rec['value'],exact_move=rec['best_move'],exact_key=rec['key']); self.save(); break
            if node['value'] is not None and node['edges']: break
            walked.append(node['key'])
            if not moves: move='pa'
            elif node['edges']:
                move=next(iter(node['edges']))
            else:
                rec=self.session.query('nnue',node['board'],node['turn'],level=self.params['L'],phase='selfplay')
                move=rec['best_move']; self.observe(node,rec,'played',move)
            node=self.child(node,move)
        self.backup()
        if walked:
            self.state['lines'].append({'nodes':walked,'boundary':node['key'],'engine_seconds':self.session.seconds()-before,
                'wall_seconds':time.monotonic()-start,'at':stamp()}); self.save()

    def backup(self):
        visiting=set(); done=set()
        def visit(key):
            if key in done: return self.nodes[key]['value']
            if key in visiting: raise RuntimeError('cycle in position DAG')
            visiting.add(key); node=self.nodes[key]
            if not node['terminal']:
                values=[-v for child in node['edges'].values() if (v:=visit(child)) is not None]
                node['value']=max(values) if values else None
            visiting.remove(key); done.add(key); return node['value']
        visit(self.root)
        # Nodes can be persisted just before an edge is linked after a crash.
        for key in self.nodes: visit(key)
        self.save()

    def distances(self):
        """Minimum cumulative deviation from requested children, root move free.

        Process every parent before its children, including forced pass edges.
        Unknown edges cost zero; disconnected/unrequested paths stay infinite.
        """
        from collections import deque
        d={key:math.inf for key in self.nodes}
        indegree={key:0 for key in self.nodes}
        for node in self.nodes.values():
            for child in node['edges'].values(): indegree[child]+=1
        todo=deque(sorted(k for k,degree in indegree.items() if degree==0))
        requested=set(self.candidates.values()); count=0
        while todo:
            key=todo.popleft(); count+=1; node=self.nodes[key]
            for move,child_key in node['edges'].items():
                child=self.nodes[child_key]
                cost=0 if node['value'] is None or child['value'] is None else node['value']+child['value']
                # The requested move itself never contributes to cumulative loss.
                if key==self.root:
                    contribution=0 if move in requested else math.inf
                else: contribution=d[key]+cost
                if cost<0: raise RuntimeError('negative deviation after backup')
                d[child_key]=min(d[child_key],contribution)
                indegree[child_key]-=1
                if indegree[child_key]==0: todo.append(child_key)
        if count!=len(self.nodes): raise RuntimeError('cycle in position DAG')
        return d

    def slack(self):
        """Topological propagation; all parents contribute before a child runs.

        Unknown edges are conservative. Passes are ordinary sign-changing
        edges, so ordering by empties alone would be incorrect.
        """
        from collections import deque
        rise={key:math.inf for key in self.nodes}
        fall=dict(rise); indegree={key:0 for key in self.nodes}
        for node in self.nodes.values():
            for child in node['edges'].values(): indegree[child]+=1
        todo=deque(sorted(k for k,d in indegree.items() if d==0)); count=0
        requested=set(self.candidates.values())
        while todo:
            key=todo.popleft(); count+=1; parent=self.nodes[key]
            for move,child_key in parent['edges'].items():
                child=self.nodes[child_key]
                if key==self.root:
                    r,f=(0,0) if move in requested else (math.inf,math.inf)
                elif parent['value'] is None or child['value'] is None:
                    r,f=0,0
                else:
                    dev=parent['value']+child['value']
                    if dev<0: raise RuntimeError('negative deviation after backup')
                    r=fall[key] if dev==0 else math.inf
                    f=dev+rise[key]
                rise[child_key]=min(rise[child_key],r)
                fall[child_key]=min(fall[child_key],f)
                indegree[child_key]-=1
                if indegree[child_key]==0: todo.append(child_key)
        if count!=len(self.nodes): raise RuntimeError('cycle in position DAG')
        return rise,fall

    def analyze(self,skip_excess_loss=True):
        rise,_=self.slack(); distances=self.distances()
        for node in sorted(self.nodes.values(),key=lambda n:(n['empties'],n['key'])):
            if node['key']==self.root or not math.isfinite(rise[node['key']]): continue
            if skip_excess_loss and distances[node['key']]>self.params.get('S',math.inf): continue
            if node['terminal'] or node['value'] is None: continue
            moves=legal(node['board'],node['turn'])
            if not moves: continue
            signature=','.join(sorted(node['edges']))
            if node['leaf_signature']==signature: continue
            remaining=sorted(set(moves)-set(node['edges']))
            if remaining:
                rec=self.session.query('nnue',node['board'],node['turn'],level=self.params['L'],moves=remaining,phase='unexplored')
                node['leaves']=[{'move':rec['best_move'],'estimate':rec['value'],'engine':'nnue','search_key':rec['key']}]
                self.observe(node,rec,'leaf',rec['best_move'])
            else: node['leaves']=[]
            node['leaf_signature']=signature; self.save()

    def pv(self,move):
        node=self.nodes[self.root]; out=[node]
        if move not in node['edges']: return out
        node=self.nodes[node['edges'][move]]
        while True:
            out.append(node)
            if node['terminal'] or node['value'] is None: break
            options=[(self.nodes[k]['value'],m,k) for m,k in node['edges'].items() if self.nodes[k]['value'] is not None]
            if not options: break
            _,_,key=min(options); node=self.nodes[key]
        return out

    def opinions(self):
        keys=set()
        for move in self.candidates.values(): keys.update(n['key'] for n in self.pv(move))
        keys.discard(self.root)
        for key in sorted(keys):
            node=self.nodes[key]
            if node['terminal'] or not legal(node['board'],node['turn']): continue
            label=str(self.params['L'])
            if label not in node['opinions']:
                rec=self.session.query('pattern',node['board'],node['turn'],level=self.params['L'],phase='second_opinion')
                node['opinions'][label]={'move':rec['best_move'],'estimate':rec['value'],'engine':'pattern','search_key':rec['key']}
                self.observe(node,rec,'pattern',rec['best_move']); self.save()

    def pending(self):
        rise,fall=self.slack(); distances=self.distances(); out=[]
        for key,node in self.nodes.items():
            if key==self.root or node['terminal']: continue
            if distances[key]>self.params.get('S',math.inf): continue
            leaves=node['leaves']+list(node['opinions'].values())
            for leaf in leaves:
                if leaf['move'] in node['edges']: continue
                if slack_eligible(node['value'],leaf['estimate'],rise[key],self.params['M']):
                    out.append({'node':key,'empties':node['empties'],'rise':rise[key],'d':distances[key],
                                'value':node['value'],**leaf})
        return sorted(out,key=lambda r:(r['rise'],r['value']-r['estimate'] if r['value'] is not None else -999,r['node'],r['move']))

    def root_values(self):
        root=self.nodes[self.root]
        reverse={transform_move(coord(i),node_key(self.state['position']['board'],self.state['position']['turn'])[3]):coord(i) for i in range(64)}
        return {(reverse[m] if m!='pa' else 'pa'):-self.nodes[k]['value'] if self.nodes[k]['value'] is not None else None for m,k in root['edges'].items()}

    def seed_game(self, move, game):
        """Import the actual first-round line, with its original search records."""
        if move in self.state.get('seeded_games',[]): return
        node=self.child(self.nodes[self.root],self.candidates[move]); walked=[]
        for row in game['steps']:
            if node_key(row['board'],row['turn'])[0]!=node['key']: raise RuntimeError('seed board mismatch')
            if row['kind']=='exact':
                node.update(terminal=True,value=row['value'],exact_move=row['canonical_move'],exact_key=row['search']['key'])
                break
            if row['kind']=='terminal':
                node.update(terminal=True,value=row['value'],exact_move='end'); break
            walked.append(node['key'])
            if row.get('search'): self.observe(node,row['search'],'played',row['canonical_move'])
            node=self.child(node,row['canonical_move'])
        else: raise RuntimeError('seed game has no boundary')
        self.state['lines'].append({'nodes':walked,'boundary':node['key'],'source':'round1',
            'requested_move':move,'engine_seconds':game['engine_seconds'],'at':stamp()})
        self.state.setdefault('seeded_games',[]).append(move); self.backup()

    def error_distribution(self):
        rows=[]; seen=set()
        for obs in self.state['observations']:
            if obs['kind'] not in ('leaf','played'): continue
            node=self.nodes[obs['node']]; move=obs['move']
            if move not in node['edges']: continue
            value=self.nodes[node['edges'][move]]['value']
            identity=(obs['node'],obs['search_key'],move)
            if value is None or identity in seen: continue
            seen.add(identity)
            band='45-50' if obs['empties']>=45 else '39-44' if obs['empties']>=39 else '31-38' if obs['empties']>=31 else '0-30'
            rows.append({**obs,'band':band,'tree_value':-value,'error':-value-obs['estimate']})
        bands={}
        for band in sorted({r['band'] for r in rows}):
            errors=[r['error'] for r in rows if r['band']==band]
            bands[band]={'count':len(errors),'min':min(errors),'max':max(errors),
                'exceed_M':sum(e>self.params['M'] for e in errors),
                'absolute_exceed_M':sum(abs(e)>self.params['M'] for e in errors),
                'histogram':{str(e):errors.count(e) for e in sorted(set(errors))}}
        return {'M':self.params['M'],'count':len(rows),'exceed_M':sum(r['error']>self.params['M'] for r in rows),
                'bands':bands,'observations':rows}

    def run(self):
        self.state['status']='RUNNING'; self.save()
        try:
            root=self.nodes[self.root]
            # If the root is already inside the boundary, still obtain each
            # requested root move's exact value rather than only the root maximum.
            for move in self.candidates.values(): self.line(self.child(root,move))
            while True:
                for node in list(self.nodes.values()):
                    for child in list(node['edges'].values()):
                        if self.nodes[child]['value'] is None: self.line(self.nodes[child])
                self.backup(); self.analyze(); self.opinions()
                pending=self.pending()
                if not pending:
                    self.state['status']='FINAL'; break
                leaf=pending[0]; self.line(self.child(self.nodes[leaf['node']],leaf['move']))
            self.state['pending']=[]
        except TimeoutError as exc:
            self.backup(); self.state.update(status='UNFINISHED',reason=str(exc),pending=self.pending())
        self.state['engine_seconds']=self.session.seconds()
        self.state['root_values']=self.root_values(); self.save()
        return self.state

    def run_staged(self,prior_engine_seconds=0):
        """Widen one durable tree; the session cap covers all four stages.

        Once the cap is used, inspect saved leaves only. In particular this
        path must not query an engine, even for a cache hit or an opinion.
        Stage records are immutable snapshots, not the current root values.
        """
        rule=[{'stage':i,'M':m,'S':s} for i,(m,s) in enumerate(STAGES,1)]
        if self.state.get('staged_rule',rule)!=rule: raise RuntimeError('staged rule mismatch')
        self.state['staged_rule']=rule
        records=self.state.setdefault('stages',[])
        if len(records)>len(STAGES): raise RuntimeError('too many stage records')
        for expected,record in zip(rule,records):
            if any(record[k]!=v for k,v in expected.items()) or record['status']!='FINAL':
                raise RuntimeError('stage record mismatch')
            if set(record['values'])!=set(self.candidates): raise RuntimeError('stage requested moves mismatch')
        self.state['status']='RUNNING'; self.state.pop('reason',None)
        for index in range(len(records),len(STAGES)):
            margin,budget=STAGES[index]
            self.params.update(M=margin,S=budget)
            self.state.update(current_stage=index+1,parameters=dict(self.params))
            self.save()
            if self.session.remaining()<=0:
                self.backup(); pending=self.pending()
                # An interrupted line with an unknown boundary cannot finish.
                unresolved=any(n['value'] is None for n in self.nodes.values())
                self.state.update(status='UNFINISHED' if pending or unresolved else 'FINAL',pending=pending)
                if pending or unresolved: self.state['reason']='position engine-time cap reached'
            else:
                self.run()
            if self.state['status']!='FINAL': break
            values=self.root_values()
            if any(values.get(move) is None for move in self.candidates):
                raise RuntimeError('stage FINAL without every requested value')
            records.append({**rule[index],'status':'FINAL',
                'values':{move:values[move] for move in self.candidates},
                'engine_seconds':prior_engine_seconds+self.session.seconds(),
                'lines':len(self.state['lines']),'nodes':len(self.nodes),'at':stamp()})
            self.state['status']='FINAL' if len(records)==len(STAGES) else 'RUNNING'
            self.save()
        if len(records)==len(STAGES):
            self.params.update(M=STAGES[-1][0],S=STAGES[-1][1])
            self.state.update(status='FINAL',pending=[],current_stage=4,parameters=dict(self.params))
        self.state.update(engine_seconds=prior_engine_seconds+self.session.seconds(),root_values=self.root_values())
        self.save()
        return self.state
