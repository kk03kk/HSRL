"""Action-specific identity/causality checks. Silence never authorizes retransmission."""
def settled_refresh(decision,old,new,receipt):
    """Independent, narrow acceptance proof when a refresh root lacks BLOCK_END.

    Keep complete=False. Require the exact submitted option, server root, next
    Options boundary and root-bound replacement of the actual old shop. A cost
    change, an input SendOption, or a new shop alone is never an acknowledgement.
    """
    b=decision.binding;r=receipt;s=r.get('submission') or {};post=r.get('post_state') or {}
    cursor=old.get('log_position') or 0;start=r.get('started_at_log_position') or 0
    if (b.kind!='refresh' or b.option_id is None or r.get('complete') or r.get('closed_by')!='next_options'
            or r.get('block_type')!='PLAY' or s.get('option_id')!=b.option_id or s.get('source')!=b.source
            or s.get('owner')!=old.get('local_player_id') or s.get('sub_option_id')!=-1 or s.get('target')!=0
            or not cursor<s.get('log_position',0)<start<r.get('log_position',0)):
        return False
    if (new.get('local_player_id')!=old.get('local_player_id') or new.get('turn')!=old.get('turn')
            or new.get('mode')!='GT_BATTLEGROUNDS' or new.get('phase')!='recruit'
            or new.get('options_pending') or new.get('client_task_list') is not None or not new.get('ready')
            or (new.get('client_submission_position') or 0)!=s['log_position']):return False
    ids=lambda d:{c['entity_id'] for c in d.get('shop',[])}
    removed=ids(old)-ids(post);added=ids(post)-ids(old)
    if not removed or not added or ids(post)!=ids(new):return False
    changes=r.get('entity_changes',[])
    gone={eid for eid,tag,prior,value in changes if tag=='ZONE' and prior=='PLAY' and value in ('REMOVEDFROMGAME','SETASIDE','GRAVEYARD')}
    bob={c.get('controller') for c in post.get('shop',[])}
    arrived={eid for eid,tag,prior,value in changes if tag=='CONTROLLER' and str(value) in {str(p) for p in bob}}
    if not removed<=gone:return False
    # A shop token can replace itself inside this very refresh. FULL_ENTITY
    # creates its child already owned by Bob, with no CONTROLLER change.
    # Require the vanished parent on this root AND ordinary arrivals beside it.
    if added<=arrived:return True
    if not added & arrived or len(bob)!=1 or None in bob or old.get('local_player_id') in bob:return False
    generated={c['entity_id'] for c in post['shop'] if c.get('zone')=='PLAY'
               and str(c.get('tags',{}).get('CREATOR')) in {str(eid) for eid in gone-ids(old)}}
    return added<=arrived|generated


def settled_play(decision,old,new,receipt):
    if receipt.get('complete') or receipt.get('closed_by')!='next_options':return False
    return departed_play(decision,old,new,receipt)


def departed_play(decision,old,new,receipt):
    """Exact submitted play + same server root + witnessed hand departure.

    Callers must require either a completed root or its next-Options boundary.
    This proves the submitted source/target, not who selected it, nor that every
    downstream battlecry/discovery or visual animation has completed.
    """
    b=decision.binding;r=receipt;s=r.get('submission') or {};post=r.get('post_state') or {}
    cursor=old.get('log_position') or 0;start=r.get('started_at_log_position') or 0
    source=next((c for c in old.get('hand',[]) if c['entity_id']==b.source),None)
    if (b.kind!='play' or b.option_id is None or not source or source.get('controller')!=old.get('local_player_id')
            or source.get('card_type') not in ('MINION','SPELL','BATTLEGROUND_SPELL')
            or r.get('kind')!='play' or r.get('block_type')!='PLAY' or r.get('source')!=b.source
            or r.get('target')!=b.target or r.get('sub_option_id')!=b.sub_option_id
            or s.get('source')!=b.source or s.get('option_id')!=b.option_id or s.get('owner')!=old.get('local_player_id')
            or s.get('target')!=(b.target or 0) or s.get('sub_option_id')!=(-1 if b.sub_option_id is None else b.sub_option_id)
            or not cursor<s.get('log_position',0)<start<r.get('log_position',0)):
        return False
    if (post.get('mode')!='GT_BATTLEGROUNDS' or post.get('local_player_id')!=old.get('local_player_id')
            or post.get('turn')!=old.get('turn') or new.get('local_player_id')!=old.get('local_player_id')
            or b.source in {c['entity_id'] for c in post.get('hand',[])}):return False
    zones={'3':'HAND','1':'PLAY','4':'GRAVEYARD','5':'REMOVEDFROMGAME','6':'SETASIDE'}
    return any(eid==b.source and tag=='ZONE' and zones.get(str(prior),str(prior))=='HAND'
        and zones.get(str(value),str(value)) in ('PLAY','GRAVEYARD','SETASIDE','REMOVEDFROMGAME')
        for eid,tag,prior,value in r.get('entity_changes',[]))


def magnetic_receipt(decision, old, new, receipt):
    """Match the exact submission and a new or stacked server attachment."""
    binding = decision.binding
    submission = receipt.get('submission') or {}
    post = receipt.get('post_state') or {}
    owner = old.get('local_player_id')
    source = next((c for c in old.get('hand', ()) if c['entity_id'] == binding.source), None)
    host = next((c for c in old.get('board', ()) if c['entity_id'] == binding.target), None)
    if (not source or not host or source.get('controller') != owner or host.get('controller') != owner
            or str(source.get('tags', {}).get('MAGNETIC')) != '1'
            or receipt.get('block_type') != 'PLAY' or receipt.get('source') != binding.source
            or receipt.get('sub_option_id') is not None or submission.get('sub_option_id') != -1
            or submission.get('owner') != owner or submission.get('source') != binding.source
            or submission.get('option_id') != binding.option_id
            or not (old.get('log_position') or 0) < submission.get('log_position', 0)
                < (receipt.get('started_at_log_position') or 0) < receipt.get('log_position', 0)
            or post.get('local_player_id') != owner or new.get('local_player_id') != owner
            or post.get('turn') != old.get('turn')):
        return 'pending'
    slot = next(i for i, card in enumerate(old['board']) if card['entity_id'] == binding.target)
    slots = {slot + 1} | ({0} if slot == 0 else set())
    requested_target = submission.get('target')
    if (receipt.get('target') not in (None, binding.target)
            or requested_target not in (0, binding.target)
            or requested_target == 0 and submission.get('position') not in slots):
        return 'rejected' if receipt.get('complete') else 'pending'
    if binding.source in {c['entity_id'] for c in post.get('board', ())}:
        return 'rejected' if receipt.get('complete') else 'pending'
    if (binding.source in {c['entity_id'] for c in post.get('hand', ())}
            or binding.target not in {c['entity_id'] for c in post.get('board', ())}):
        return 'pending'
    changes = receipt.get('entity_changes', ())
    created = {eid for eid, tag, _, value in changes if tag == 'CREATOR' and str(value) == str(binding.source)}
    if root_attaches_source_to_target(changes,binding.source,binding.target):return 'applied'
    other_hosts = {str(c['entity_id']) for c in post['board'] if c['entity_id'] != binding.target}
    if receipt.get('complete') and any(eid in created and tag == 'ATTACHED' and str(value) in other_hosts
                                       for eid, tag, _, value in changes):
        return 'rejected'
    stack = receipt.get('stacked_magnetic_attachment')
    if stack:
        if stack[1] == binding.target:
            return 'applied'
        if receipt.get('complete'):
            return 'rejected'
    return 'pending'


def root_attaches_source_to_target(changes,source,target):
    """Verify both tags on the same attachment inside the matching PLAY root."""
    attached={eid for eid,tag,_,value in changes if tag=='ATTACHED' and str(value)==str(target)}
    return any(eid in attached and tag=='CREATOR' and str(value)==str(source)
               for eid,tag,_,value in changes)


def settled_shop_activation(decision,old,new,r):
    """Exact targeted activation with root-bound destruction and spawned effect."""
    b=decision.binding;s=r.get('submission') or {};post=r.get('post_state') or {}
    if (b.kind!='activate' or b.target is None or r.get('complete') or r.get('closed_by')!='next_options'
            or r.get('kind')!='activate' or r.get('block_type')!='PLAY' or r.get('source')!=b.source
            or r.get('target')!=b.target or r.get('sub_option_id')!=b.sub_option_id
            or s.get('source')!=b.source or s.get('target')!=b.target or s.get('option_id')!=b.option_id
            or s.get('owner')!=old.get('local_player_id') or s.get('sub_option_id')!=-1
            or not (old.get('log_position') or 0)<s.get('log_position',0)<r.get('started_at_log_position',0)<r.get('log_position',0)
            or post.get('mode')!='GT_BATTLEGROUNDS' or post.get('turn')!=old.get('turn')
            or post.get('local_player_id')!=old.get('local_player_id') or new.get('local_player_id')!=old.get('local_player_id')):return False
    source=next((c for z in ('board','controls') for c in old.get(z,[]) if c['entity_id']==b.source),None)
    current=next((c for z in ('board','controls') for c in post.get(z,[]) if c['entity_id']==b.source),None)
    if not source or not current or source.get('controller')!=old.get('local_player_id') or any(source.get(k)!=current.get(k) for k in ('controller','card_id')):return False
    prior={c['entity_id'] for c in old.get('shop',[])};now={c['entity_id'] for c in post.get('shop',[])}
    changes=r.get('entity_changes',[])
    return (b.target in prior and b.target not in now
        and any(e==b.target and t=='ZONE' and a=='PLAY' and v=='GRAVEYARD' for e,t,a,v in changes)
        and any(e!=b.target and t=='ZONE' and a=='SETASIDE' and v=='PLAY' for e,t,a,v in changes))


def settled_buy(decision,old,new,receipt):
    """A shop purchase whose root lacks BLOCK_END but moved exactly that card.

    The 00:06 run bought BG28_845 (entity 9314): gold 10->8, the card entered
    the hand, but the server root was closed only by the next Options, with no
    recorded SendOption. Require the exact root, PLAY->HAND, controller transfer
    to us and not an earlier turn; keep complete=False and never resend.
    """
    b=decision.binding;r=receipt
    if (b.kind!='buy' or r.get('kind')!='buy' or r.get('block_type')!='PLAY'
            or r.get('source')!=b.source or r.get('complete') or r.get('closed_by')!='next_options'):
        return False
    if not (old.get('log_position') or 0)<(r.get('started_at_log_position') or 0)<(r.get('log_position') or 0):
        return False
    post=r.get('post_state') or new
    if (post.get('mode')!='GT_BATTLEGROUNDS' or post.get('turn',0)<old.get('turn')
            or post.get('local_player_id')!=old.get('local_player_id')
            or new.get('local_player_id')!=old.get('local_player_id')
            or new.get('turn',0)<old.get('turn')):return False
    changes=r.get('entity_changes',[])
    zone=any(eid==b.source and tag=='ZONE' and prior=='PLAY' and value=='HAND'
             for eid,tag,prior,value in changes)
    transferred=any(eid==b.source and tag=='CONTROLLER' and str(value)==str(old['local_player_id'])
                    for eid,tag,_,value in changes)
    if not zone or not transferred or any(c['entity_id']==b.source for c in new.get('shop',[])):
        return False
    if any(c['entity_id']==b.source for c in new.get('hand',[])):
        return True
    # The purchased entity may be consumed before the next Options. The
    # golden card receives several COPIED_FROM updates, one per ingredient.
    submission=r.get('submission') or {}
    if (new.get('turn')!=old.get('turn') or submission.get('owner')!=old['local_player_id']
            or submission.get('option_id')!=b.option_id or submission.get('target')!=b.source
            or not old['log_position']<submission.get('log_position',0)<r['started_at_log_position']):
        return False
    bought=next((c for c in old.get('shop',[]) if c['entity_id']==b.source),None)
    if not bought or (b.source,'ZONE','HAND','SETASIDE') not in map(tuple,changes):
        return False
    prior=old.get('hand',[])+old.get('board',[])
    current=new.get('hand',[])+new.get('board',[])
    prior_ids={c['entity_id'] for c in prior}
    remaining={c['entity_id'] for c in current}
    ingredients={c['entity_id'] for c in prior if c['card_id']==bought['card_id']} - remaining
    copied={}
    for eid,tag,_,value in changes:
        if tag=='COPIED_FROM_ENTITY_ID' and str(value).isdigit():
            copied.setdefault(eid,set()).add(int(value))
    for card in current:
        if card['entity_id'] in prior_ids or str(card.get('tags',{}).get('PREMIUM'))!='1':
            continue
        seen=set()
        stack=[card['entity_id']]
        while stack:
            eid=stack.pop()
            if eid not in seen:
                seen.add(eid)
                stack.extend(copied.get(eid,()))
        if b.source in seen and len(ingredients & seen)>=2:
            return True
    return False


def settled_sell(decision,old,new,receipt):
    """A real sell whose root was closed by the next Options, without SendOption.

    The 00:56 run sold entity 3460: it left the board (PLAY->SETASIDE) but the
    root had complete=False and submission=null, so the old verifier left the
    intent pending for 120 s and halted. Require the exact root, ownership at
    the old board, the zone departure, the same player/mode and no earlier turn.
    """
    b=decision.binding;r=receipt
    if (b.kind!='sell' or r.get('kind')!='sell' or r.get('block_type')!='PLAY'
            or r.get('source')!=b.source or r.get('complete') or r.get('closed_by')!='next_options'):
        return False
    if not (old.get('log_position') or 0)<(r.get('started_at_log_position') or 0)<(r.get('log_position') or 0):
        return False
    post=r.get('post_state') or new
    if (post.get('mode')!='GT_BATTLEGROUNDS' or post.get('turn',0)<old.get('turn')
            or post.get('local_player_id')!=old.get('local_player_id')
            or new.get('local_player_id')!=old.get('local_player_id')
            or new.get('turn',0)<old.get('turn')):return False
    owned=next((c for c in old.get('board',[]) if c['entity_id']==b.source),None)
    if not owned or owned.get('controller')!=old.get('local_player_id'):return False
    if b.source in {c['entity_id'] for c in new.get('board',[])}:return False
    changes=r.get('entity_changes',[])
    return any(eid==b.source and tag=='ZONE' and prior=='PLAY'
               and value in ('SETASIDE','GRAVEYARD','REMOVEDFROMGAME')
               for eid,tag,prior,value in changes)


def settled_upgrade(decision,old,new,r):
    """Exact submitted upgrade, root-bound tier change and next Options.

    A higher tier alone could be another action. A missing outer BLOCK_END
    remains incomplete; the matching submission and owned tier delta prove it.
    """
    b=decision.binding;s=r.get('submission') or {};post=r.get('post_state') or {}
    source=next((c for c in old.get('controls',[]) if c['entity_id']==b.source),None)
    tier=old.get('tavern_tier');owner=old.get('local_player_id')
    if (b.kind!='upgrade' or not isinstance(tier,int) or not source or source.get('controller')!=owner
            or 'techup' not in source.get('card_id','').lower()
            or r.get('kind')!='upgrade' or r.get('source')!=b.source or r.get('block_type')!='PLAY'
            or r.get('complete') or r.get('closed_by')!='next_options'
            or s.get('source')!=b.source or s.get('option_id')!=b.option_id or s.get('owner')!=owner
            or s.get('target')!=0 or s.get('sub_option_id')!=-1
            or not (old.get('log_position') or 0)<s.get('log_position',0)<r.get('started_at_log_position',0)<r.get('log_position',0)
            or post.get('mode')!='GT_BATTLEGROUNDS' or post.get('local_player_id')!=owner
            or post.get('turn')!=old.get('turn') or post.get('tavern_tier')!=tier+1
            or new.get('local_player_id')!=owner or new.get('turn',0)<old.get('turn')
            or (new.get('tavern_tier') or 0)<tier+1):return False
    owned={c['entity_id'] for c in old.get('controls',[]) if c.get('controller')==owner
           and c.get('card_type') in ('PLAYER','HERO')}
    return any(eid in owned and tag=='PLAYER_TECH_LEVEL' and str(a)==str(tier) and str(v)==str(tier+1)
               for eid,tag,a,v in r.get('entity_changes',[]))


def freeze_control_changed(receipt, source):
    return (receipt.get('source')==source and receipt.get('block_type')=='PLAY'
            and any(eid==source and tag=='TAG_SCRIPT_DATA_NUM_1'
                    and str(prior).isdigit() and str(value).isdigit() and int(value)>int(prior)
                    for eid,tag,prior,value in receipt.get('entity_changes',())))


def settled_freeze(decision,old,new,receipt):
    b=decision.binding
    if b.kind!='freeze' or receipt.get('complete') or receipt.get('closed_by')!='next_options':return False
    owner=old.get('local_player_id')
    s=receipt.get('submission') or {}
    return (new.get('mode')=='GT_BATTLEGROUNDS' and new.get('local_player_id')==owner
            and (new.get('turn') or 0)>=(old.get('turn') or 0)
            and any(c['entity_id']==b.source and c.get('controller')==owner
                    and 'lockall' in c.get('card_id','').lower() for c in old.get('controls',()))
            and (old.get('log_position') or 0)<s.get('log_position',0)<receipt.get('started_at_log_position',0)<receipt['log_position']
            and s.get('source')==b.source and s.get('owner')==owner and b.option_id is not None
            and s.get('option_id')==b.option_id and s.get('sub_option_id')==-1 and s.get('target')==0
            and (freeze_control_changed(receipt,b.source) or first_freeze_toggle(b,old,new,receipt)))


def first_freeze_toggle(binding,old,new,receipt):
    """A newly created LockAll button may lack its initial zero counter."""
    source=binding.source
    if (receipt.get('block_type')!='PLAY' or receipt.get('source')!=source
            or new.get('turn')!=old.get('turn') or new.get('phase')!='recruit'
            or new.get('client_submission_position')!=receipt['submission']['log_position']
            or not any(eid==source and tag=='TAG_SCRIPT_DATA_NUM_1' and prior in ('',None) and str(value)=='1'
                       for eid,tag,prior,value in receipt.get('entity_changes',()))):
        return False
    def flags(state):
        return {c['entity_id']:str(c.get('tags',{}).get('FROZEN','0')) for c in state.get('shop',())}
    prior,current=flags(old),flags(new)
    return prior.keys()==current.keys() and any({prior[e],current[e]}=={'0','1'} for e in prior)


def _wrathguard_progress(binding,old,post):
    if binding.kind!='activate' or binding.target is not None or binding.sub_option_id is not None:
        return False
    increments={'BG36_362':[2,1],'BG36_362_G':[4,2]}
    def card(state):
        return next((c for c in state.get('board',[]) if c['entity_id']==binding.source
                     and c.get('card_id') in increments and c.get('controller')==old['local_player_id']),None)
    original,changed=card(old),card(post)
    if (not original or not changed or original['card_id']!=changed['card_id']
            or not isinstance(old.get('gold'),int) or post.get('gold')!=old['gold']-1):
        return False
    tags=('TAG_SCRIPT_DATA_NUM_1','TAG_SCRIPT_DATA_NUM_2')
    previous=[str(original['tags'].get(k,'')) for k in tags]
    latest=[str(changed['tags'].get(k,'')) for k in tags]
    return (all(value.isdecimal() for value in previous+latest)
            and [int(b)-int(a) for a,b in zip(previous,latest)]==increments[original['card_id']])


def _paid_activation_reward(binding,old,post,receipt):
    owner=old['local_player_id']
    source=next((c for c in old.get('board',[]) if c['entity_id']==binding.source and c.get('controller')==owner),None)
    if source is None:return False
    cost=str(source.get('tags',{}).get('INTERACTABLE_OBJECT_COST',''))
    if not (cost.isdecimal() and int(cost)>0 and isinstance(old.get('gold'),int)
            and post.get('gold')==old['gold']-int(cost)):
        return False
    prior={c['entity_id'] for c in old.get('hand',[])}
    admitted={c['entity_id'] for c in post.get('hand',[]) if c.get('controller')==owner and c['entity_id'] not in prior}
    return any(eid in admitted and tag=='ZONE' and prev=='SETASIDE' and value=='HAND'
               for eid,tag,prev,value in receipt.get('entity_changes',[]))


def _engineer_progress(binding,old,post,changes):
    if binding.kind!='activate' or binding.target is None or binding.sub_option_id is not None:
        return False
    owner=old['local_player_id']
    prior={c['entity_id']:c for c in old.get('board',[]) if c.get('controller')==owner}
    latest={c['entity_id']:c for c in post.get('board',[]) if c.get('controller')==owner}
    source,target=binding.source,binding.target
    if source==target or any(eid not in prior or eid not in latest or
                             prior[eid]['card_id']!=latest[eid]['card_id'] for eid in (source,target)):
        return False
    cost=str(prior[source].get('tags',{}).get('INTERACTABLE_OBJECT_COST',''))
    if (prior[source]['card_id'] not in ('BG31_301','BG31_301_G') or not cost.isdecimal() or int(cost)<=0
            or not isinstance(old.get('gold'),int) or post.get('gold')!=old['gold']-int(cost)):
        return False
    announced=any(eid==source and tag=='CARD_TARGET' and str(value)==str(target)
                  for eid,tag,_,value in changes)
    increases={tag for eid,tag,previous,value in changes if eid==target
               and tag in ('TAG_SCRIPT_DATA_NUM_1','ATK','HEALTH') and str(previous).isdecimal()
               and str(value).isdecimal() and int(value)>int(previous)}
    return announced and ('TAG_SCRIPT_DATA_NUM_1' in increases or {'ATK','HEALTH'}<=increases)


def _tipper_activation(binding, old, post, changes, source):
    """Verify the one-shot gold-cap increase inside this exact submitted PLAY."""
    owner = old['local_player_id']
    cap_gain = {'BG34_Giant_604': 1, 'BG34_Giant_604_G': 2}[source['card_id']]
    card = next((c for c in post.get('board', []) if c['entity_id'] == binding.source
                 and c.get('controller') == owner and c.get('card_id') == source['card_id']), None)
    if (binding.target is not None or binding.sub_option_id is not None or card is None
            or source['tags'].get('INTERACTABLE_OBJECT') != '1'
            or source['tags'].get('INTERACTABLE_OBJECT_COST') != '1'
            or card['tags'].get('INTERACTABLE_OBJECT') != '0'):
        return False
    players = {c['entity_id'] for c in old.get('controls', [])
               if c.get('controller') == owner and c.get('card_type') == 'PLAYER'}
    amounts = {}
    for eid, tag, prior, value in changes:
        if eid in players and tag in ('NUM_RESOURCES_SPENT_THIS_GAME', '3148'):
            if str(prior).isdecimal() and str(value).isdecimal():
                amounts[tag] = amounts.get(tag, 0) + int(value) - int(prior)
    return (amounts == {'NUM_RESOURCES_SPENT_THIS_GAME': 1, '3148': cap_gain}
            and any(eid == binding.source and tag == 'INTERACTABLE_OBJECT'
                    and str(prior) == '1' and str(value) == '0'
                    for eid, tag, prior, value in changes))


def _paid_activation_exhausted(binding, old, post, changes):
    """A paid, single use activation can spend its benefit outside the hand."""
    owner = old['local_player_id']
    source = next((c for c in old.get('board', ()) if c['entity_id'] == binding.source
                   and c.get('controller') == owner), None)
    if source is None:
        return False
    current = next((c for c in post.get('board', ()) if c['entity_id'] == binding.source
                    and c.get('controller') == owner and c.get('card_id') == source['card_id']), None)
    cost = str(source['tags'].get('INTERACTABLE_OBJECT_COST', ''))
    if (binding.target is not None or binding.sub_option_id is not None or current is None
            or not cost.isdecimal() or int(cost) <= 0 or not isinstance(old.get('gold'), int)
            or post.get('gold') != old['gold'] - int(cost)
            or source['tags'].get('INTERACTABLE_OBJECT') != '1'
            or current['tags'].get('INTERACTABLE_OBJECT') != '0'):
        return False
    players = {c['entity_id'] for c in old.get('controls', ())
               if c.get('controller') == owner and c.get('card_type') == 'PLAYER'}
    spent = sum(int(value) - int(prior) for eid, tag, prior, value in changes
                if eid in players and tag == 'NUM_RESOURCES_SPENT_THIS_GAME'
                and str(prior).isdecimal() and str(value).isdecimal())
    return (spent == int(cost)
            and any(eid == binding.source and tag == 'INTERACTABLE_OBJECT' and prior == '1' and value == '0'
                    for eid, tag, prior, value in changes))


def _free_activation_consumed(binding, old, post, changes):
    # A single-use activation is consumed even if its guess gives no reward,
    # and can also target a card (e.g. Slip-Slop targeting a tavern spell in hand).
    if binding.kind!='activate' or binding.sub_option_id is not None:
        return False
    if (binding.target is not None and not any(
            eid==binding.source and tag=='CARD_TARGET' and str(value)==str(binding.target)
            for eid,tag,_,value in changes)):
        return False
    owner=old['local_player_id']
    source=next((c for c in old.get('board',()) if c['entity_id']==binding.source and c.get('controller')==owner),None)
    return (source is not None and source.get('tags',{}).get('INTERACTABLE_OBJECT')=='1'
            and str(source['tags'].get('INTERACTABLE_OBJECT_COST','0'))=='0'
            and isinstance(old.get('gold'),int) and post.get('gold')==old['gold']
            and any(c['entity_id']==binding.source and c.get('card_id')==source['card_id']
                    and c.get('controller')==owner and c.get('tags',{}).get('INTERACTABLE_OBJECT')=='0'
                    for c in post.get('board',()))
            and any(eid==binding.source and tag=='INTERACTABLE_OBJECT' and prior=='1' and value=='0'
                    for eid,tag,prior,value in changes))


def settled_activation(decision,old,new,receipt,previous_options=()):
    """A click-driven activation whose root was closed by the next Options.

    The 13:41/13:55 runs used a hero power and an activated object; the server
    opened the exact PLAY root (source, our SendOption) but never printed the
    outer BLOCK_END, so the old verifier stayed pending for 120 s and halted
    both games. Accept only: exact submission, exact root identity/order, same
    game/player/turn, an Options boundary close, and a root-bound state change
    (zone/controller/tag) as the effect. complete stays False and nothing is
    resent.
    """
    b=decision.binding;r=receipt;s=r.get('submission') or {};post=r.get('post_state') or {}
    if b.kind not in ('hero_power','activate','dark_gift') or r.get('complete') or r.get('closed_by')!='next_options':
        return False
    expected='activate' if b.kind=='dark_gift' else b.kind
    if (r.get('kind')!=expected or r.get('block_type')!='PLAY' or r.get('source')!=b.source
            or r.get('target')!=b.target or r.get('sub_option_id')!=b.sub_option_id
            or not s or s.get('source')!=b.source
            or s.get('owner')!=old.get('local_player_id')
            or s.get('sub_option_id')!=(-1 if b.sub_option_id is None else b.sub_option_id)
            or s.get('target')!=(b.target or 0)
            or not (old.get('log_position') or 0)<s.get('log_position',0)<r.get('started_at_log_position',0)<r.get('log_position',0)):
        return False
    # HERO_POWER incomplete roots carry no post_state (the parser only snapshots
    # REFRESH/PLAY/ACTIVATE/UPGRADE on an Options boundary), so for a hero power
    # it is optional but must agree when present. Activations keep requiring it.
    if b.kind=='hero_power':
        if post and (post.get('mode')!='GT_BATTLEGROUNDS'
                     or post.get('local_player_id')!=old.get('local_player_id')
                     or post.get('turn')!=old.get('turn')):return False
    elif (not post or post.get('mode')!='GT_BATTLEGROUNDS'
          or post.get('local_player_id')!=old.get('local_player_id')
          or post.get('turn')!=old.get('turn')):return False
    if (new.get('mode')!='GT_BATTLEGROUNDS' or new.get('local_player_id')!=old.get('local_player_id')
            or new.get('turn',0)<old.get('turn')):return False
    # The options-list ordinal can change while Unity resolves a click. For
    # this exact single untargeted ability, source + cost + both rendered
    # numbers establish the effect independently of a renumbered ordinal.
    if type(s.get('option_id')) is int and s['option_id']>=0 and _wrathguard_progress(b,old,post):
        return True
    changes=r.get('entity_changes',[])
    if b.kind=='activate':
        source=next((c for c in old.get('board',[]) if c['entity_id']==b.source
                     and c.get('controller')==old['local_player_id']
                     and c.get('card_id') in ('BG34_Giant_604','BG34_Giant_604_G')),None)
        if source is not None:
            from .actions import plain_power_options
            options={o['id'] for o in plain_power_options(previous_options,b.source) if o.get('error')=='NONE'}
            same_authorization=s.get('option_id')==b.option_id or {b.option_id,s.get('option_id')}<=options
            if not same_authorization or s.get('position')!=0:return False
            return _tipper_activation(b,old,post,changes,source)
    if s.get('option_id')!=b.option_id:
        from .actions import plain_power_options
        legal={o['id'] for o in plain_power_options(previous_options,b.source) if o.get('error')=='NONE'}
        if (b.kind!='activate' or b.sub_option_id is not None
                or not {b.option_id,s.get('option_id')}<=legal
                or s.get('position')!=0):
            return False
        return (_free_activation_consumed(b,old,post,changes) or _paid_activation_exhausted(b,old,post,changes)
                or _paid_activation_reward(b,old,post,r))
    if b.kind=='activate' and s.get('position')==0 and (
            _free_activation_consumed(b,old,post,changes) or _paid_activation_exhausted(b,old,post,changes)):
        return True
    if _engineer_progress(b,old,post,changes):return True
    # The effect must be bound to this root: a zone/controller/tag change, or
    # (hero power) the power becoming exhausted/activated for this turn.
    if any(tag in ('ZONE','CONTROLLER') or (eid==b.source and (
            tag=='EXHAUSTED' and str(value)=='1' or
            tag=='HEROPOWER_ACTIVATIONS_THIS_TURN' and str(value).isdecimal()
            and str(prior or 0).isdecimal() and int(value)>int(prior or 0)))
           for eid,tag,prior,value in changes):
        return True
    power=next((c for c in post.get('controls',[]) if c['entity_id']==b.source),None)
    prior=next((c for c in old.get('controls',[]) if c['entity_id']==b.source),None)
    return bool(power and prior and b.kind=='hero_power'
                and power.get('tags',{}).get('EXHAUSTED')=='1'
                and prior.get('tags',{}).get('EXHAUSTED')!='1')


def verify(decision,before,after,*,require_playback=True,allow_options_boundary=False):
    if before['game_id']!=after['game_id']: return 'context_changed'
    b=decision.binding;old=before['client'];new=after['client']
    if (old.get('local_player_id') is not None and new.get('local_player_id') is not None
            and new['local_player_id']!=old['local_player_id']):
        return 'pending'
    if b.kind=='end':
        if old.get('local_player_id') is not None and new.get('local_player_id') is None:return 'pending'
        prior,current=old.get('turn'),new.get('turn')
        if isinstance(prior,int) and isinstance(current,int) and current<prior:return 'pending'
        advanced=isinstance(prior,int) and isinstance(current,int) and current>prior
        combat_started=old.get('phase')!=new['phase'] and new['phase'] in ('combat','game_over')
        return 'applied' if advanced or combat_started else 'pending'
    if require_playback and (new.get('client_task_list') is not None or new.get('options_pending')): return 'pending'
    if after['revision']<=before['revision']: return 'pending'
    if b.branches and b.sub_option_id is None:return 'pending'
    if b.targets and b.target is None:
        # A source/hand transition alone cannot acknowledge a target the model
        # has not selected. Human/default targeting is not our completed action.
        return 'pending'
    expected_kind={'move':'reorder','magnetize':'play','target':'choose','dark_gift':'activate'}.get(b.kind,b.kind)
    receipts=[r for r in new.get('resolutions',[]) if r['kind']==expected_kind and r['source']==b.source
        and (r.get('complete') or allow_options_boundary and
             (settled_refresh(decision,old,new,r) or settled_play(decision,old,new,r)
              or settled_shop_activation(decision,old,new,r) or settled_buy(decision,old,new,r)
              or settled_sell(decision,old,new,r) or settled_upgrade(decision,old,new,r)
              or settled_freeze(decision,old,new,r)
              or settled_activation(decision,old,new,r,before.get('options',()))
              or b.kind=='magnetize' and r.get('closed_by')=='next_options'
                 and magnetic_receipt(decision,old,new,r)=='applied'))
        and r.get('log_position',-1)>(old.get('log_position') or 0)
        and (r.get('started_at_log_position') or r.get('log_position',-1))>(old.get('log_position') or 0)]
    if b.kind == 'magnetize':
        results = {magnetic_receipt(decision,old,new,r) for r in receipts}
        if 'applied' in results:return 'applied'
        if 'rejected' in results:return 'rejected'
        receipts = []
    elif b.target is not None:
        receipts=[r for r in receipts if r.get('target')==b.target]
    if b.sub_option_id is not None:
        receipts=[r for r in receipts if r.get('sub_option_id')==b.sub_option_id]
    if b.kind=='choose':
        receipts=[r for r in receipts if r.get('block_type')=='CHOICE:'+str(b.choice_id)
                  and r.get('choice_owner') in (None,old.get('local_player_id'))]
        if before.get('action_profile') == '37.2-hsrl':
            request = str(b.choice_id)
            submitted = new.get('choice_sends', {}).get(request)
            if not submitted or submitted[0] != b.source or submitted[1] <= old.get('log_position', 0):
                return 'pending'
            receipts = [r for r in receipts if r.get('log_position',0) > submitted[1]]
            if old.get('timewarp_menu'):
                debit = new.get('market_debits', {}).get(request)
                quote = next((c['tags'].get('COST') for c in old['choices'] if c['entity_id'] == b.source), None)
                if (not debit or len(debit) != 4 or debit[0] != b.source or str(debit[1]) != quote
                        or debit[3] <= debit[2] or not any(r.get('log_position') == debit[2] for r in receipts)):
                    return 'pending'
                # Payment is final even if playback still exposes the old menu.
                return 'applied'
    def ids(data,zone): return [c['entity_id'] for c in data.get(zone,[])]
    if not receipts:
        # A completed, locally submitted PLAY on a different hand entity is
        # decisive when our source is still in hand. Triggers and stale roots
        # lack the fresh matching submission and remain unverified.
        if b.kind in ('play','magnetize') and old.get('turn')==new.get('turn') and new.get('phase')=='recruit':
            before_hand=set(ids(old,'hand'));after_hand=set(ids(new,'hand'))
            cutoff=old.get('log_position') or 0
            if b.source in before_hand and b.source in after_hand:
                for receipt in new.get('resolutions',[]):
                    played=receipt.get('source');submission=receipt.get('submission') or {}
                    submitted_at=submission.get('log_position') or 0
                    if (receipt.get('kind')=='play' and receipt.get('block_type')=='PLAY' and receipt.get('complete')
                            and played!=b.source and played in before_hand and played not in after_hand
                            and submission.get('source')==played and submission.get('owner')==old.get('local_player_id')
                            and submitted_at==new.get('client_submission_position')
                            and cutoff<submitted_at<=(receipt.get('log_position') or 0)):
                        return 'rejected'
        return 'pending'
    if b.kind=='buy':
        if b.source in ids(new,'hand')+ids(new,'board') and b.source not in ids(new,'shop'): return 'applied'
        if any(r.get('closed_by')=='next_options' and settled_buy(decision,old,new,r) for r in receipts):
            return 'applied'
        # Immediate triple: follow the matching root's explicit copy graph only.
        prior=set(ids(old,'hand')+ids(old,'board'))
        for r in receipts:
            transferred=any(eid==b.source and tag=='CONTROLLER' and str(value)==str(old['local_player_id'])
                for eid,tag,_,value in r.get('entity_changes',[]))
            edges={int(eid):int(value) for eid,tag,_,value in r.get('entity_changes',[])
                   if tag=='COPIED_FROM_ENTITY_ID' and str(value).isdigit()}
            if transferred:
                for eid in set(ids(new,'hand')+ids(new,'board'))-prior:
                    seen=set()
                    while eid in edges and eid not in seen:
                        seen.add(eid);eid=edges[eid]
                        if eid==b.source: return 'applied'
    elif b.kind=='sell':
        if b.source not in ids(new,'board'): return 'applied'
    elif b.kind in ('play','magnetize'):
        if b.source not in ids(new,'hand'):
            if b.kind=='play' and b.position is not None:
                # Unity uses 1-based insertion positions, with zero also
                # denoting the left/default edge. A matched root alone must
                # not turn a witnessed wrong-slot submission into success.
                positions=[r['submission'].get('position') for r in receipts if r.get('submission')
                    and r['submission'].get('source')==b.source
                    and r['submission'].get('owner')==old.get('local_player_id')
                    and r['submission'].get('log_position',0)>(old.get('log_position') or 0)]
                allowed={b.position+1}|({0} if b.position==0 else set())
                if positions and all(p not in allowed for p in positions):return 'rejected'
            return 'applied'
    elif b.kind=='upgrade':
        if new['tavern_tier']>old['tavern_tier']: return 'applied'
    elif b.kind=='refresh':
        if ids(new,'shop')!=ids(old,'shop'): return 'applied'
    elif b.kind=='freeze':
        # Real 255790 acknowledges each LockAll toggle with a PLAY root on the
        # button entity and increments that button's TAG_SCRIPT_DATA_NUM_1.
        # There is also a TRIGGER root, but it belongs to the 3-of-a-kind
        # checker, not to this button, so it can never prove our click.  The
        # receipt's post_state is the exact end-of-root snapshot; the live shop
        # can remain visually FROZEN for several seconds after that snapshot.
        if any(freeze_control_changed(r,b.source) for r in receipts):
            return 'applied'
        frozen=lambda d:{c['entity_id']:c['tags'].get('FROZEN','0') for c in d.get('shop',[])}
        prior,current=frozen(old),frozen(new)
        if new.get('turn')==old.get('turn') and any(current[e]!=prior[e] for e in prior.keys() & current.keys()):
            return 'applied'
        control=lambda d:next((c.get('tags',{}).get('TAG_SCRIPT_DATA_NUM_1') for c in d.get('controls',[]) if c['entity_id']==b.source),None)
        prior_count,new_count=control(old),control(new)
        if (new.get('turn')==old.get('turn') and str(prior_count).isdigit() and str(new_count).isdigit()
                and int(new_count)>int(prior_count)):return 'applied'
    elif b.kind=='move':
        # A source that is no longer on the board cannot be reordered; keep the
        # intent unresolved instead of raising out of the receipt poll.
        wanted=ids(old,'board')
        if b.source not in wanted:return 'pending'
        wanted.insert(b.position,wanted.pop(wanted.index(b.source)))
        if ids(new,'board')==wanted or any(ids(r.get('post_state') or {},'board')==wanted for r in receipts):
            return 'applied'
        # A source-matched root proves delivery. An incorrect final order is
        # a mismatch and stops the controller with its ledger still intact.
        if (not new.get('options_pending') and new.get('client_task_list') is None
                and new.get('ready',True) and set(ids(new,'board'))==set(wanted)):
            return 'rejected'
    elif b.kind in ('choose','target','cancel'):
        if (new.get('interaction') or {}).get('request_id')!=b.choice_id: return 'applied'
    elif b.kind in ('hero_power','activate','dark_gift'):
        # Matching completed server root proves acceptance, not effect benefit.
        return 'applied'
    return 'pending'
