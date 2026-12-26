using System.Text;
using SkiaSharp;

namespace ConsoleApp1;

/**
 * Representing an object and the confidence of that prediction. No limit on Confidence; otherwise, use PercentPrediction.
 */
public class Prediction(string name, float confidence) : IComparable<Prediction>
{
    public string Name { get; set; } = name;
    public virtual float Confidence { get; set; } = confidence;
    public int CompareTo(Prediction? other)
    {
        if (other == null) return 1;
        var dif = -Confidence.CompareTo(other.Confidence);
        if (dif != 0) return dif;
        return -string.CompareOrdinal(Name, other.Name);
    }
}

/**
 * A prediction class whose confidence cannot exceed 1f.
 */
public class PercentPrediction(string name, float confidence) : Prediction(name, Math.Clamp(confidence, 0f, 1f))
{
    private float _confidence = Math.Clamp(confidence, 0f, 1f);
    
    public override float Confidence
    {
        get  => _confidence;
        set => _confidence = Math.Clamp(value, 0f, 1f);
    }
}

public class Bird(int id, DateTime dateTime, SKRectI bounds)
{
    public int MissedFrames = 0;
    public int Id = id;
    public SKRectI Bounds = bounds;
    
    public string BirdName => BirdPredictions.First().Name;
    public float Confidence => BirdPredictions.First().Confidence;
    public DateTime DateTime = dateTime;
    
    private SortedSet<Prediction> BirdPredictions = [];

    public override string ToString()
    {
        var sb = new StringBuilder();
        sb.Append($"{DateTime},");
        
        //append possible alternatives:
        var count = 0;
        foreach (var p in BirdPredictions)
        {
            if (count++ == 3) break;
            sb.Append($",{p.Name},{p.Confidence}");
        }
        return sb.ToString();
    }

    public void MissedFrame()
    {
        ++MissedFrames;
    }

    public void addPrediction(Prediction prediction)
    {
        BirdPredictions.Add(prediction);
    }

    public void addPredictions(IEnumerable<Prediction> predictions)
    {
        BirdPredictions.UnionWith(predictions);
    }
}