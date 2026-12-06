/// Optional UI-free tools for fixed-camera industrial vision.
library industrial_vision;

import 'dart:math' as math;
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'vision_assignment.dart';

/// Pixel coordinates in the original, upright frame. Right/bottom exclusive.
class VisionBox {
  VisionBox(this.left, this.top, this.right, this.bottom) {
    if (left < 0 || top < 0 || right <= left || bottom <= top) {
      throw ArgumentError('Invalid box');
    }
  }
  final int left, top, right, bottom;
  int get width => right - left;
  int get height => bottom - top;
  double get x => (left + right) / 2;
  double get y => (top + bottom) / 2;
  double iou(VisionBox b) {
    final w = math.max(0, math.min(right,b.right)-math.max(left,b.left));
    final h = math.max(0, math.min(bottom,b.bottom)-math.max(top,b.top));
    final intersection = w*h;
    return intersection / (width*height+b.width*b.height-intersection);
  }
  img.Image crop(img.Image frame) {
    if (right > frame.width || bottom > frame.height) {
      throw ArgumentError('Box outside frame');
    }
    return img.copyCrop(frame,x:left,y:top,width:width,height:height);
  }
}

/// Class-agnostic foreground proposals using an empty reference belt frame.
/// Requires fixed exposure/camera and separated foreground objects.
class ReferenceBeltDetector {
  ReferenceBeltDetector(img.Image background, {
    this.threshold = 35, this.minArea = 100, this.padding = 4,
    this.maxPixels = 2000000,
  }) : _background = img.Image.from(background) {
    if (threshold < 1 || threshold > 255 || minArea < 1 ||
        padding < 0 || maxPixels < 1) {
      throw ArgumentError('Invalid detector configuration');
    }
  }
  final img.Image _background;
  final int threshold, minArea, padding, maxPixels;
  List<VisionBox> detect(img.Image frame) {
    final w = frame.width, h = frame.height;
    if (w != _background.width || h != _background.height ||
        w*h > maxPixels) {
      throw ArgumentError('Reference and frame must have equal supported dimensions');
    }
    final mask = Uint8List(w*h);
    for (var y=0;y<h;y++) {
      for (var x=0;x<w;x++) {
        final a=frame.getPixel(x,y), b=_background.getPixel(x,y);
        final delta=math.max((a.r-b.r).abs(),
            math.max((a.g-b.g).abs(),(a.b-b.b).abs()));
        if (delta >= threshold) mask[y*w+x]=1;
      }
    }
    final queue=Int32List(w*h);
    final boxes=<VisionBox>[];
    for (var start=0;start<mask.length;start++) {
      if (mask[start]==0) continue;
      var head=0, tail=1;
      queue[0]=start; mask[start]=0;
      var left=w, right=0, top=h, bottom=0;
      void enqueue(int i) {
        if (mask[i]!=0) { mask[i]=0; queue[tail++]=i; }
      }
      while(head<tail) {
        final i=queue[head++], x=i%w, y=i~/w;
        left=math.min(left,x); right=math.max(right,x+1);
        top=math.min(top,y); bottom=math.max(bottom,y+1);
        if(x>0) enqueue(i-1);
        if(x+1<w) enqueue(i+1);
        if(y>0) enqueue(i-w);
        if(y+1<h) enqueue(i+w);
      }
      if(tail>=minArea) {
        boxes.add(VisionBox(math.max(0,left-padding),
          math.max(0,top-padding),math.min(w,right+padding),
          math.min(h,bottom+padding)));
      }
    }
    return boxes;
  }
}

class VisionObservation {
  VisionObservation(this.box, this.label, this.confidence) {
    if (label.isEmpty || !confidence.isFinite ||
        confidence<0 || confidence>1) {
      throw ArgumentError('Invalid observation');
    }
  }
  final VisionBox box;
  final String label;
  final double confidence;
}

/// Optional decoder contract: adapters return boxes in original frame pixels.
typedef VisionDetector = Future<List<VisionObservation>> Function(img.Image frame);
typedef CropClassifier = Future<({String label, double confidence})>
    Function(Uint8List encodedCrop);

/// Classify each foreground component using the existing classification engine.
Future<List<VisionObservation>> classifyBeltFrame(img.Image frame,
    ReferenceBeltDetector detector, CropClassifier classify) async {
  final result=<VisionObservation>[];
  for(final box in detector.detect(frame)) {
    final prediction=await classify(Uint8List.fromList(img.encodePng(box.crop(frame))));
    result.add(VisionObservation(box,prediction.label,prediction.confidence));
  }
  return result;
}

enum CountingDirection { positive, negative, both }
enum CountingAxis { x, y }

/// Global assignment is opt-in; the legacy greedy matcher remains default.
enum AssociationStrategy { greedy, optimal }

class CrossingEvent {
  const CrossingEvent(this.trackId,this.label,this.direction);
  final int trackId;
  final String label;
  final CountingDirection direction;
}

class _Track {
  _Track(this.id,this.box);
  final int id;
  VisionBox box;
  int missed=0, side=0, hits=0;
  bool counted=false;
  double vx=0, vy=0;
  final votes=<String,double>{};
}

/// Greedy one-to-one centroid/IoU tracker with constant-velocity prediction.
/// Each track can generate at most one crossing event per session.
/// Occlusion, identity switches and long gaps can still cause errors.
class LineCrossingCounter {
  LineCrossingCounter({
    required this.line, this.axis=CountingAxis.x,
    this.direction=CountingDirection.positive,
    this.deadBand=3, this.maxDistance=80, this.maxMissed=3,
    this.minHits=2, this.minConfidence=0.8,
    this.classThresholds=const {}, this.unknownLabel='UNKNOWN',
    this.associationStrategy = AssociationStrategy.greedy,
  }) {
    if (!line.isFinite || !deadBand.isFinite || deadBand<0 ||
        !maxDistance.isFinite || maxDistance<=0 || maxMissed<0 ||
        minHits<2 || !minConfidence.isFinite || minConfidence<0 ||
        minConfidence>1 || classThresholds.values.any(
          (v)=>!v.isFinite || v<0 || v>1)) {
      throw ArgumentError('Invalid counting configuration');
    }
  }
  final double line,deadBand,maxDistance,minConfidence;
  final int maxMissed,minHits;
  final CountingAxis axis;
  final CountingDirection direction;
  final AssociationStrategy associationStrategy;
  final Map<String,double> classThresholds;
  final String unknownLabel;
  final _tracks=<int,_Track>{};
  final _counts=<String,int>{};
  int _next=1;
  Map<String,int> get counts => Map.unmodifiable(_counts);
  int get total => _counts.values.fold(0,(a,b)=>a+b);
  int _side(VisionBox b) {
    final v=(axis==CountingAxis.x?b.x:b.y)-line;
    return v>deadBand?1:v< -deadBand?-1:0;
  }
  List<CrossingEvent> update(List<VisionObservation> observations) {
    final candidates=<({int id,int index,double cost})>[];
    for(final t in _tracks.values) {
      for(var i=0;i<observations.length;i++) {
        final b=observations[i].box;
        final dx=b.x-t.box.x-t.vx*(t.missed+1);
        final dy=b.y-t.box.y-t.vy*(t.missed+1);
        final distance=math.sqrt(dx*dx+dy*dy);
        if(distance<=maxDistance) {
          candidates.add((id:t.id,index:i,
            cost:distance/maxDistance+0.25*(1-t.box.iou(b))));
        }
      }
    }
    candidates.sort((a,b)=>a.cost.compareTo(b.cost));
    Iterable<({int id,int index,double cost})> matches = candidates;
    if (associationStrategy == AssociationStrategy.optimal && _tracks.isNotEmpty) {
      final ids = _tracks.keys.toList();
      final rows = {for (var i=0; i<ids.length; i++) ids[i]:i};
      final costs = List.generate(ids.length,
        (_) => List<double?>.filled(observations.length, null));
      for (final candidate in candidates) {
        costs[rows[candidate.id]!][candidate.index] = candidate.cost;
      }
      final assignment = minimumCostAssignment(costs);
      matches = [
        for (var row=0; row<assignment.length; row++)
          if (assignment[row] != null)
            (id: ids[row], index: assignment[row]!, cost: costs[row][assignment[row]!]!),
      ];
    }
    final usedTracks=<int>{}, usedObs=<int>{};
    final events=<CrossingEvent>[];
    void observe(_Track t, VisionObservation o) {
      final elapsed=t.missed+1;
      if(t.hits>0) {
        t.vx=(o.box.x-t.box.x)/elapsed;
        t.vy=(o.box.y-t.box.y)/elapsed;
      }
      t.box=o.box; t.missed=0; t.hits++;
      final threshold=classThresholds[o.label]??minConfidence;
      final label=o.confidence>=threshold?o.label:unknownLabel;
      t.votes.update(label,(v)=>v+o.confidence,ifAbsent:()=>o.confidence);
      final side=_side(o.box);
      if(side==0) return;
      if(t.side!=0 && t.side!=side && !t.counted && t.hits>=minHits) {
        final d=side>0?CountingDirection.positive:CountingDirection.negative;
        if(direction==CountingDirection.both || direction==d) {
          final ranked=t.votes.entries.toList()
            ..sort((a,b)=>b.value.compareTo(a.value));
          final label=ranked.first.key;
          t.counted=true;
          _counts.update(label,(v)=>v+1,ifAbsent:()=>1);
          events.add(CrossingEvent(t.id,label,d));
        }
      }
      t.side=side;
    }
    for(final c in matches) {
      if(usedTracks.contains(c.id)||usedObs.contains(c.index)) continue;
      usedTracks.add(c.id); usedObs.add(c.index);
      observe(_tracks[c.id]!,observations[c.index]);
    }
    for(final t in _tracks.values) {
      if(!usedTracks.contains(t.id)) t.missed++;
    }
    _tracks.removeWhere((_,t)=>t.missed>maxMissed);
    for(var i=0;i<observations.length;i++) {
      if(usedObs.contains(i)) continue;
      final t=_Track(_next++,observations[i].box);
      _tracks[t.id]=t;
      observe(t,observations[i]);
    }
    return events;
  }
  void reset() { _tracks.clear(); _counts.clear(); _next=1; }
}

/// Basic image diagnostics, not a universal acceptance score.
class ImageQualityMetrics {
  const ImageQualityMetrics(this.brightness,this.contrast,this.sharpness);
  final double brightness,contrast,sharpness;
  static ImageQualityMetrics measure(img.Image image) {
    if(image.width<3 || image.height<3) throw ArgumentError('Image too small');
    double gray(int x,int y) {
      final p=image.getPixel(x,y);
      return 0.299*p.r+0.587*p.g+0.114*p.b;
    }
    double sum=0,sq=0,lapSum=0,lapSq=0;
    var n=0;
    for(var y=1;y<image.height-1;y++) {
      for(var x=1;x<image.width-1;x++) {
        final g=gray(x,y);
        final lap=gray(x-1,y)+gray(x+1,y)+gray(x,y-1)+gray(x,y+1)-4*g;
        sum+=g; sq+=g*g; lapSum+=lap; lapSq+=lap*lap; n++;
      }
    }
    return ImageQualityMetrics(sum/n,
      math.sqrt(math.max(0.0,sq/n-math.pow(sum/n,2))),
      math.max(0.0,lapSq/n-math.pow(lapSum/n,2)).toDouble());
  }
}

/// In-memory reference index. Supply embeddings from the same model and
/// preprocessing pipeline. Persist externally; thresholds need calibration.
class EmbeddingIndex {
  EmbeddingIndex();
  final _vectors=<String,List<List<double>>>{};
  int? _dimension;
  List<double> _normalize(List<double> v) {
    if(v.isEmpty || v.any((x)=>!x.isFinite) ||
       (_dimension!=null && v.length!=_dimension)) {
      throw ArgumentError('Invalid embedding');
    }
    final norm=math.sqrt(v.fold<double>(0,(s,x)=>s+x*x));
    if(norm==0 || !norm.isFinite) throw ArgumentError('Invalid embedding norm');
    return v.map((x)=>x/norm).toList(growable:false);
  }
  void add(String label,List<double> vector) {
    if(label.isEmpty) throw ArgumentError('Empty label');
    final normalized=_normalize(vector);
    _dimension??=vector.length;
    (_vectors[label]??=[]).add(normalized);
  }
  /// JSON-compatible snapshot. Store with the embedding model's identity.
  Map<String, List<List<double>>> toJson() => {
    for (final e in _vectors.entries)
      e.key: e.value.map((v) => List<double>.of(v)).toList(),
  };

  /// Restore a snapshot, validating dimensions and vector values.
  factory EmbeddingIndex.fromJson(Map<String, dynamic> json) {
    final index = EmbeddingIndex();
    for (final entry in json.entries) {
      final vectors = entry.value;
      if (vectors is! List) throw FormatException('Expected vector list');
      for (final vector in vectors) {
        if (vector is! List || vector.any((v) => v is! num)) {
          throw FormatException('Expected numeric vector');
        }
        index.add(entry.key, vector.map((v) => (v as num).toDouble()).toList());
      }
    }
    return index;
  }

  void remove(String label) {
    _vectors.remove(label);
    if(_vectors.isEmpty) _dimension=null;
  }
  ({String label,double similarity})? match(List<double> vector,{
    double minSimilarity=0.8,double minMargin=0.05}) {
    if(!minSimilarity.isFinite || minSimilarity< -1 || minSimilarity>1 ||
      !minMargin.isFinite || minMargin<0 || minMargin>2) {
      throw ArgumentError('Invalid similarity thresholds');
    }
    final q=_normalize(vector);
    final scores=<({String label,double similarity})>[];
    for(final entry in _vectors.entries) {
      var best=-1.0;
      for(final v in entry.value) {
        var dot=0.0;
        for(var i=0;i<q.length;i++) {dot+=q[i]*v[i];}
        best=math.max(best,dot.clamp(-1.0,1.0).toDouble());
      }
      scores.add((label:entry.key,similarity:best));
    }
    scores.sort((a,b)=>b.similarity.compareTo(a.similarity));
    if(scores.isEmpty || scores.first.similarity<minSimilarity ||
      (scores.length>1 && scores.first.similarity-scores[1].similarity<minMargin)) {
      return null;
    }
    return scores.first;
  }
}
