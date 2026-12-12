"""Positive ordinary discovery evidence, independent of server availability.

Adapted from the read-only HearthstoneAI reference's bg_agent/live_interactions.py
discover_regions. Full row geometry is bound to existing calibrated hit points;
it does not identify cards from their art or choose an alternative action.
"""
import numpy as np


def plain_discovery(data):
    """Client-owned one-of-N card offer with no separate confirmation."""
    choice=data.get('interaction') or {}
    cards=data.get('choices',())
    owner=data.get('local_player_id')
    card_offer=all(c['card_type'] in ('MINION','SPELL','BATTLEGROUND_SPELL')
                   and c.get('tags',{}).get('QUEST')!='1' for c in cards)
    power_offer=all(c['card_type']=='HERO_POWER' for c in cards)
    return (owner is not None and choice.get('owner')==owner and choice.get('mode')=='choice'
            and choice.get('choice_type')=='GENERAL' and choice.get('min_select')==choice.get('max_select')==1
            and choice.get('display_state') not in ('hidden','waiting') and not data.get('timewarp_menu')
            and 2<=len(cards)<=6 and (card_offer or power_offer))


def crew_offer_row(data, proof):
    """Nellie's owned three-pirate offer may use a different header."""
    choice=data.get('interaction') or {}
    return (plain_discovery(data) and len(data['choices'])==3 and proof.get('visible')
            and all(c['card_type']=='MINION' for c in data['choices'])
            and any(c['entity_id']==choice.get('source_entity') and c['card_id']=='BG34_Giant_074t'
                    for c in data.get('board',()))
            and (proof.get('evidence','').startswith('paired_straight_discovery_rails_at_every_calibrated_hit')
                 or proof.get('evidence')=='adaptive_bounded_card_edges_at_calibrated_hits')
            and len(proof.get('rails',()))==3 and all(min(pair)>=.85 for pair in proof['rails']))


def strong_offer_edges(data,proof):
    """A blue title is optional. Require both independent rails of every offered card."""
    n=len(data.get('choices',()))
    rails=proof.get('rails',())
    boxes=proof.get('boxes',())
    evidence=proof.get('evidence','').split(';')[0]
    return (plain_discovery(data) and proof.get('visible') and len(boxes)==len(rails)==n
            and evidence in ('paired_straight_discovery_rails_at_every_calibrated_hit',
                             'adaptive_bounded_card_edges_at_calibrated_hits')
            and all(len(pair)==2 and min(pair)>=.85 for pair in rails)
            and all(.10<=w<=.30 and h>=.20 for x,y,w,h in boxes)
            and all(a[0]+a[2]<b[0] for a,b in zip(boxes,boxes[1:])))


def discovery_hit(data,proof,source):
    """Map the server's ordered entities to measured card centers. Never pick another slot."""
    ids=[c['entity_id'] for c in data['choices']]
    boxes=proof.get('boxes',())
    if (not plain_discovery(data) or not proof.get('visible') or proof.get('kind') not in (2,5)
            or proof.get('entities')!=ids or len(set(ids))!=len(ids) or source not in ids
            or len(boxes)!=len(ids) or proof.get('dim_entity')==source):
        return None
    if not (proof.get('discover_banner') or strong_offer_edges(data,proof)
            or proof.get('evidence')=='complete_colored_choice_row_at_calibrated_hits'):
        return None
    i=ids.index(source)
    x,y,w,h=boxes[i]
    hit=(x+w/2,y+h/2)
    if w<=0 or h<=0 or not (0<hit[0]<1 and 0<hit[1]<1):
        return None
    if [j for j,(u,v,a,b) in enumerate(boxes) if u<hit[0]<u+a and v<hit[1]<v+b]!=[i]:
        return None
    return hit


def discover_banner(hsv):
    """Client 258741's wide blue-edged choice header above the tavern."""
    height,width=hsv.shape[:2]
    band=hsv[round(height*.099):round(height*.144),round(width*.345):round(width*.655)]
    hue,saturation,value=np.moveaxis(band,2,0)
    blue=(hue>=91)&(hue<=132)&(saturation>65)&(value>140)
    return bool(blue.size and np.mean(blue.any(axis=0))>=.8)


def compact_discover_frames(hsv,hits):
    """Measure an aligned three-card row while its clickable frames are small."""
    import cv2

    height,width=hsv.shape[:2]
    green=cv2.inRange(hsv,np.array([38,95,95]),np.array([78,255,255]))
    boxes=[]
    shifts=[]
    wings=np.ones((1,3),np.uint8)
    gaps=np.ones((6,1),np.uint8)
    for x,y in hits:
        top,bottom=round((y-.074)*height),round((y+.173)*height)
        columns=[]
        for low,high in ((x-.087,x-.038),(x+.038,x+.087)):
            start,stop=round(low*width),round(high*width)
            strip=green[top:bottom,start:stop]
            filled=cv2.morphologyEx(cv2.dilate(strip,wings),cv2.MORPH_CLOSE,gaps)
            support=(filled>0).mean(axis=0)
            best=int(support.argmax())
            if support[best]<.70:return None
            columns.append((start+best)/width)
        left,right=columns
        shift=(left+right)/2-x
        if not (.105<=right-left<=.151 and abs(shift)<=.035):return None
        shifts.append(shift)
        boxes.append((left,top/height,right-left,(bottom-top)/height))
    if max(b[2] for b in boxes)-min(b[2] for b in boxes)>.021 or max(shifts)-min(shifts)>.018:return None
    return boxes


def power_fragments(mask,count):
    """Join near-touching, equally tall power-card fragments, then measure rails.

    Adapted from the read-only reference's live_choices.power_card_row. This
    returns outer boxes for the caller's calibrated-hit checks, not new clicks.
    """
    import cv2
    height,width=mask.shape
    joined=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours,_=cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    parts=sorted((cv2.boundingRect(c) for c in contours),key=lambda b:b[0])
    frames=[]
    for x,y,w,h in parts:
        if not (.035*width<w<.30*width and .26*height<h<.66*height
                and .18*height<y<.50*height and .15<w/h<1.3):continue
        if frames:
            px,py,pw,ph=frames[-1];right=max(px+pw,x+w);bottom=max(py+ph,y+h)
            if (-.003*width<=x-px-pw<=.012*width and abs(y-py)<.025*height
                    and .8<h/ph<1.25 and right-px<.30*width):
                frames[-1]=(px,min(py,y),right-px,bottom-min(py,y));continue
        frames.append((x,y,w,h))
    if len(frames)!=count or any(not (.10*width<w<.30*width and .4<w/h<1.3) for x,y,w,h in frames):return []
    return [(x/width,y/height,w/width,h/height) for x,y,w,h in frames]


def paired_rails(mask,hits,width,height,scale,min_support=.55):
    """Measured long rails for every pinned hit; artwork connectivity is irrelevant."""
    xs=[p[0] for p in hits];supports=[];boxes=[]
    for index,(px,py) in enumerate(hits):
        pair=[];observed=[]
        # Stay inside this hit's own slot; a neighboring card's opposite edge
        # must never stand in for the missing rail of this candidate.
        left=max(.06,(xs[index-1]+px)/2 if index else px-.18)
        right=min(.94,(px+xs[index+1])/2 if index+1<len(hits) else px+.18)
        for x0,x1 in ((left,px-.055),(px+.055,right)):
            y0=max(0,py-.10);y1=min(1,py+.15)
            patch=mask[round(y0*height*scale):round(y1*height*scale),
                       round(x0*width*scale):round(x1*width*scale)]
            columns=np.mean(patch>0,axis=0) if patch.size else np.array([0.])
            pair.append(float(columns.max()))
            observed.append(float((round(x0*width*scale)+int(np.argmax(columns)))/(width*scale)))
        supports.append(pair);boxes.append((observed[0],y0,observed[1]-observed[0],y1-y0))
    valid=bool(hits) and all(min(pair)>min_support for pair in supports) and all(.12<box[2]<.30 for box in boxes)
    valid=valid and all(a[0]+a[2]<b[0] for a,b in zip(boxes,boxes[1:]))
    return dict(visible=valid,boxes=boxes,rails=supports,evidence='paired_straight_discovery_rails_at_every_calibrated_hit')


def adaptive_rails(mask,hits,width,height,scale,min_support=.65):
    """Last-resort rail finder for layout variants (large/small card rows).

    The calibrated hit is only guaranteed to be *inside* the card; some panels
    (e.g. the big "进行选择" spell row) place the cards 3 % off the inherited
    spacing, which made every fixed-offset strip miss one rail and blocked the
    row for ~11 s. Search a bounded window per side, then require a plausible
    card width and that the hit lies between the two rails.
    """
    supports=[];boxes=[]
    for index,(px,py) in enumerate(hits):
        y0=max(0,py-.10);y1=min(1,py+.15)
        band=mask[round(y0*height*scale):round(y1*height*scale)]
        if not band.size:return dict(visible=False,boxes=[],rails=[],evidence='adaptive_rails_unavailable')
        columns=np.mean(band>0,axis=0)
        def best(lo,hi):
            a=max(0,round(lo*width*scale));b=min(columns.size,round(hi*width*scale))
            if b<=a:return 0.,None
            index=a+int(np.argmax(columns[a:b]))
            return float(columns[a:b].max()),float(index/(width*scale))
        left=(hits[index-1][0]+px)/2 if index else px-.125
        right=(hits[index+1][0]+px)/2 if index+1<len(hits) else px+.125
        left_support,left_x=best(max(left,px-.125),px-.025)
        right_support,right_x=best(px+.025,min(right,px+.125))
        supports.append([left_support,right_support])
        boxes.append((left_x,right_x))
    widths=[right-left for left,right in boxes if left is not None and right is not None]
    valid=(len(widths)==len(hits) and all(min(pair)>min_support for pair in supports)
           and all(.10<=width<=.22 for width in widths))
    if valid and len(boxes)>1:
        valid=all(current[1]<following[0] for current,following in zip(boxes,boxes[1:]))
    framed=[(left,y0,right-left,y1-y0) for (left,right) in boxes] if valid else []
    return dict(visible=valid,boxes=framed,rails=supports,
                evidence='adaptive_bounded_card_edges_at_calibrated_hits')


def slot_colors(image,profile,data):
    """Per-slot (purple/green, gold) rail support for highlight-difference checks."""
    import cv2
    from .practical import PracticalGeometry
    cards=data.get('choices',[]);count=len(cards)
    if not 1<=count<=6:return []
    kind=5 if all(c['card_type']=='HERO_POWER' for c in cards) else 6 if all(
        c['card_type']=='BATTLEGROUND_TRINKET' for c in cards) else 7 if any(c.get('tags',{}).get('QUEST')=='1' for c in cards) else 2
    points,_=PracticalGeometry(profile).locations(dict(client=data,view=dict(pending=kind)))
    width,height=image.size;scale=min(1,1000/width)
    hsv=cv2.cvtColor(cv2.resize(np.asarray(image.convert('RGB')),None,fx=scale,fy=scale),cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    base=np.where((h>125)&(h<175)&(s>65)&(v>50),True,False) if kind==6 else \
        (cv2.inRange(hsv,np.array([35,95,100]),np.array([112,255,255]))>0)
    gold=(h>=12)&(h<35)&(s>95)&(v>100)
    rows=[]
    for card in cards:
        px,py=points['entity:'+str(card['entity_id'])];pair_b=[];pair_g=[]
        for left,right in ((px-.09,px-.04),(px+.04,px+.09)):
            y0=round((py-.045)*height*scale);y1=round((py+.045)*height*scale)
            x0=round(left*width*scale);x1=round(right*width*scale)
            for pair,mask in ((pair_b,base),(pair_g,gold)):
                patch=mask[y0:y1,x0:x1]
                pair.append(float(np.mean(np.any(patch,axis=1))) if patch.size else 0)
        rows.append(dict(entity=card['entity_id'],base=pair_b,gold=pair_g))
    return rows


def gold_only_slots(rows,min_support=.65):
    """Slots whose only frame evidence is gold (a golden card or a highlight)."""
    return {row['entity'] for row in rows
            if min(row['gold'])>min_support and min(row['base'])<=min_support}


def measured_slot_colors(image, proof):
    """Measure contiguous colour on the witnessed card edges, outside card art."""
    import cv2
    width,height=image.size;scale=min(1,1000/width)
    hsv=cv2.cvtColor(cv2.resize(np.asarray(image.convert('RGB')),None,fx=scale,fy=scale),cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    base=(h>=35)&(h<=112)&(s>=95)&(v>=100)
    gold=(h>=12)&(h<35)&(s>95)&(v>100)
    rows=[]
    for entity,(left,top,w,tall) in zip(proof['entities'],proof['boxes']):
        y0,y1=(round(y*height*scale) for y in (top+.14*tall,top+.86*tall))
        supports=[]
        for edge in (left,left+w):
            x0,x1=(round(x*width*scale) for x in (max(0,edge-.009),min(1,edge+.009)))
            bands=[mask[y0:y1,x0:x1] for mask in (base,gold)]
            supports.append([float(np.mean(band,axis=0).max()) if band.size else 0. for band in bands])
        rows.append(dict(entity=entity,base=[a[0] for a in supports],gold=[a[1] for a in supports]))
    return rows


def _complete_contours(boxes,hits,mask,width,height,scale,min_support):
    if len(boxes)!=len(hits):return False
    if max(b[1] for b in boxes)-min(b[1] for b in boxes)>.045:return False
    if max(b[2] for b in boxes)/min(b[2] for b in boxes)>1.18:return False
    if max(b[3] for b in boxes)/min(b[3] for b in boxes)>1.15:return False
    centers=[x+w/2 for x,y,w,h in boxes]
    if abs((centers[0]+centers[-1])/2-.5)>.12:return False
    if len(boxes)>1:
        gaps=np.diff(centers)
        if min(gaps)<.12 or max(gaps)/min(gaps)>1.2:return False
        if any(a[0]+a[2]>=b[0] for a,b in zip(boxes,boxes[1:])):return False
    for (px,py),(x,y,w,h) in zip(hits,boxes):
        if not x+w*.15<=px<=x+w*.85 or not y+h*.15<=py<=y+h*.85:return False
        for left in (x,x+w*.9):
            rail=mask[round((y+h*.25)*height*scale):round((y+h*.75)*height*scale),
                      round(left*width*scale):round((left+w*.1)*width*scale)]
            if not rail.size or np.mean(np.any(rail>0,axis=1))<min_support:return False
    return True


def market_row(image, data):
    """Measure the 258741 alternate-tavern row by its tier badges and blue currency."""
    import cv2
    cards = data["choices"]
    result = dict(visible=False, boxes=[], entities=[c["entity_id"] for c in cards], kind=8)
    row = data.get("market_row_entities", result["entities"])
    if (len(row) != len(set(row)) or not 1 <= len(row) <= 6
            or [e for e in row if e in result["entities"]] != result["entities"]):
        return result
    result["row_entities"] = row
    if (not 1 <= len(cards) <= 6 or any(c["tags"].get("BACON_TIMEWARPED") != "1" for c in cards)
            or [c["position"] for c in cards] != list(range(1, len(cards) + 1))):
        return result
    rgb = np.asarray(image.convert("RGB").resize((1000, 625)), dtype=np.uint8)
    red, green, blue = rgb[569:594,705:735].astype(float).transpose(2,0,1)
    if np.mean((blue > green * 1.08) & (blue > red * 1.45) & (blue > 80)) < .035:
        return result
    result["chronum_visible"] = True
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = ((hue > 130) & (hue < 173) & (saturation > 75) & (value > 60)).astype(np.uint8)
    mask[:166] = 0
    mask[208:] = 0
    components = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((3,3), np.uint8)))[2][1:]
    badges = sorted((int(x+w/2), int(y+h/2)) for x,y,w,h,n in components
                    if 220 < x < 770 and 14 <= w <= 26 and 15 <= h <= 27 and n >= 210)
    result["badges"] = badges
    if len(badges) != len(row) or max(y for _,y in badges)-min(y for _,y in badges) > 4:
        return result
    if any(not 73 <= right[0]-left[0] <= 89 for left,right in zip(badges,badges[1:])):
        return result
    if abs((badges[0][0]+badges[-1][0])/2-500) > 5:
        return result
    boxes = [(x/1000-.025,(y+20)/625,.05,.067) for entity,(x,y) in zip(row,badges) if entity in result["entities"]]
    return dict(result,visible=True,boxes=boxes,evidence="blue Chronum and aligned alternate-tavern tier badges")


def market_hover_hit(before, after, entity, hit):
    """The enlarged tooltip can cover adjacent cards on one side of its source."""
    if not (before.get("visible") and after.get("chronum_visible") and before["entities"] == after["entities"]
            and entity in before["entities"] and hit is not None):
        return False
    if before.get("row_entities") != after.get("row_entities"):
        return False
    source = before["row_entities"].index(entity)
    left, top, width, height = before["boxes"][before["entities"].index(entity)]
    if not (left < hit[0] < left+width and top < hit[1] < top+height):
        return False
    original = before["badges"]
    surviving = set()
    for x, y in after.get("badges", ()):
        same = [i for i,(ox,oy) in enumerate(original) if abs(x-ox) <= 4 and abs(y-oy) <= 7]
        if len(same) != 1 or same[0] in surviving:
            return False
        surviving.add(same[0])
    if source not in surviving or len(surviving) < min(2,len(original)):
        return False
    hidden = sorted(set(range(len(original))) - surviving)
    return (not hidden or hidden == list(range(hidden[0], hidden[-1]+1))
            and (hidden[-1] < source or hidden[0] > source))


def inspect(image,profile,data,*,hovered_entity=None,min_support=.55,selected_entity=None):
    import cv2
    if data.get("timewarp_menu"):
        return market_row(image, data)
    from .practical import PracticalGeometry
    cards=data.get('choices',[]);count=len(cards)
    kind=5 if cards and all(c['card_type']=='HERO_POWER' for c in cards) else 6 if cards and all(
        c['card_type']=='BATTLEGROUND_TRINKET' for c in cards) else 7 if any(c.get('tags',{}).get('QUEST')=='1' for c in cards) else 2
    # Time-warp/discover panels in 255790 can show five options.  The rail
    # detector already accepts 1..6 ordinary cards; keep the family choice
    # independent from the old four-card assumption.
    result=dict(visible=False,boxes=[],entities=[c['entity_id'] for c in cards],kind=kind)
    if not 1<=count<=6:return result
    points,_=PracticalGeometry(profile).locations(dict(client=data,view=dict(pending=kind)))
    width,height=image.size;scale=min(1,1000/width)
    hsv=cv2.cvtColor(cv2.resize(np.asarray(image.convert('RGB')),None,fx=scale,fy=scale),cv2.COLOR_RGB2HSV)
    if kind in (2,5):result['discover_banner']=discover_banner(hsv)
    if kind==6:
        # Trinkets have purple rails; a *golden* trinket paints them gold (the
        # 13:55 run offered 三联奖品 with a gold right rail; the 19:48 run
        # offered two fully golden trinkets). Gold is therefore a legitimate
        # frame colour and never a reason to reject the row by itself; the
        # stale-highlight guard moved to the press-time comparison against the
        # admitted frame (frame_gate / slot_colors).
        h,s,v=cv2.split(hsv);purple=(h>125)&(h<175)&(s>65)&(v>50)
        gold=(h>=12)&(h<35)&(s>95)&(v>100)
        supports=[];box_rows=[]
        if count!=4:return result
        for card in cards:
            px,py=points['entity:'+str(card['entity_id'])];pair_p=[];pair_g=[]
            # Rails sit ~0.066 from the hit; the neighbouring card's rail is at
            # ~0.094. Keep both strips inside that band so a slot can never
            # borrow its neighbour's edge.
            for left,right in ((px-.085,px-.045),(px+.045,px+.085)):
                y0=round((py-.045)*height*scale);y1=round((py+.045)*height*scale)
                x0=round(left*width*scale);x1=round(right*width*scale)
                for pair,mask in ((pair_p,purple),(pair_g,gold)):
                    patch=mask[y0:y1,x0:x1]
                    pair.append(float(np.mean(np.any(patch,axis=1))) if patch.size else 0)
            supports.append(pair_p);box_rows.append(pair_g)
        # Gold alone also matches brown shop/board decorations on a recruit
        # screen, so a real trinket row must still show a purple frame on both
        # sides of at least one calibrated slot (all measured real panels do,
        # including the one with two fully golden trinkets; the recruit frames
        # that used to be false positives show none).
        purple_sides=sum(1 for pair in supports if min(pair)>=min_support)
        visible=purple_sides>=1 and all(min(max(p,g) for p,g in zip(supports[i],box_rows[i]))>min_support
                                        for i in range(count))
        boxes=[(points['entity:'+str(c['entity_id'])][0]-.09,points['entity:'+str(c['entity_id'])][1]-.045,.18,.09)
               for c in cards]
        if not visible:
            adaptive=adaptive_rails(purple|gold,[points['entity:'+str(c['entity_id'])] for c in cards],
                                    width,height,scale,min_support=min_support)
            if adaptive['visible'] and purple_sides>=1:
                return dict(result,visible=True,boxes=adaptive['boxes'],rails=supports,gold_rails=box_rows,
                            evidence=adaptive['evidence'])
        return dict(result,visible=visible,boxes=boxes,rails=supports,gold_rails=box_rows,
                    evidence='four_paired_purple_or_golden_trinket_rails_at_calibrated_hits')
    # Ordinary frames are green, but a *golden* (premium) card is painted gold
    # and the 21:17 run's spell/discover rows were blocked for up to 11 s by a
    # single golden card. Gold is frame evidence; the stale-highlight guard is
    # the press-time comparison with the admitted frame.
    mask=cv2.inRange(hsv,np.array([35,95,100]),np.array([112,255,255]))
    h,s,v=cv2.split(hsv)
    gold_mask=(h>=12)&(h<35)&(s>95)&(v>100)
    if hovered_entity in result['entities']:
        # Ordinary and power choices gain a golden hover outline. Keep all
        # siblings green; constrain the extra color to this source's own slot.
        index=result['entities'].index(hovered_entity)
        xs=[points['entity:'+str(c['entity_id'])][0] for c in cards]
        left=(xs[index-1]+xs[index])/2 if index else max(.06,xs[index]-.18)
        right=(xs[index]+xs[index+1])/2 if index+1<count else min(.94,xs[index]+.18)
        gold=cv2.inRange(hsv,np.array([12,95,100]),np.array([34,255,255]))
        x0,x1=round(left*width*scale),round(right*width*scale)
        mask[:,x0:x1]=cv2.bitwise_or(mask[:,x0:x1],gold[:,x0:x1])
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for contour in contours:
        x,y,w,h=[v/scale for v in cv2.boundingRect(contour)]
        ordinary=(.12*width<w<.30*width and .29*height<h<.63*height and .18*height<y<.48*height and .3<w/h<1)
        if kind==5:
            ordinary=(.10*width<w<.30*width and .26*height<h<.66*height and .18*height<y<.50*height and .4<w/h<1.3)
        quest=(.10*width<w<.27*width and .10*height<h<.25*height and .50*height<y<.76*height and 1.1<w/h<2.8)
        if quest if kind==7 else ordinary:boxes.append((x/width,y/height,w/width,h/height))
    boxes.sort()
    if len(boxes)!=count and kind==5:boxes=power_fragments(mask,count)
    hits=[points['entity:'+str(c['entity_id'])] for c in cards]
    if _complete_contours(boxes,hits,mask,width,height,scale,min_support):
        return dict(result,visible=True,boxes=boxes,evidence='complete_colored_choice_row_at_calibrated_hits')
    if kind not in (2,5):return result
    # Even the expected contour count can contain a misleading bounding box.
    # Require independent, paired rails at every hit when the contour proof fails.
    frame_mask=cv2.bitwise_or(mask,(gold_mask.astype(np.uint8)*255))
    proof=paired_rails(frame_mask,hits,width,height,scale,min_support=min_support)
    if proof['visible']:
        return dict(result,**{**proof,'evidence':proof['evidence']+';golden frames allowed'})
    if kind==2 and count==3 and min_support==.55:
        compact=compact_discover_frames(hsv,hits) if result['discover_banner'] and hovered_entity is None else None
        if compact:
            return dict(result,visible=True,boxes=compact,evidence='aligned compact discovery frames with selectable green rims')
        # Permit one dim outer rail during discovery entrance. Every card
        # still needs one strong edge, and the selected card needs both.
        rails=proof['rails']
        weak=[i for i,pair in enumerate(rails) if min(pair)<=min_support]
        if (len(weak)==1 and result['entities'][weak[0]]!=selected_entity
                and max(rails[weak[0]])>=.85 and min(rails[weak[0]])>.42):
            relaxed=paired_rails(frame_mask,hits,width,height,scale,min_support=.42)
            if relaxed['visible']:
                return dict(result,**{**relaxed,'evidence':'three_aligned_discovery_slots_one_dim_sibling',
                                     'dim_entity':result['entities'][weak[0]]})
    adaptive=adaptive_rails(mask,hits,width,height,scale,min_support=min_support)
    if adaptive['visible'] and (count==1 or strong_offer_edges(data,adaptive)):
        return dict(result,**adaptive)
    return dict(result,**proof)
