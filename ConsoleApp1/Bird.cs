using System.Text;
using SkiaSharp;

namespace ConsoleApp1;

public class Bird(int id, string birdName, float confidence, DateTime dateTime, SKRectI bounds)
{
    public int MissedFrames = 0;
    public int Id = id;
    public SKRectI Bounds = bounds;
    
    public string BirdName = birdName;
    public float Confidence = confidence;
    public DateTime DateTime = dateTime;
    
    public (string, float)[] alternateBirdOptions = new (string birdName, float certainty)[2];

    public override string ToString()
    {
        var sb = new StringBuilder();
        sb.Append($"{BirdName},{Confidence},{DateTime}");
        //append possible alternatives:
        foreach (var alternate in alternateBirdOptions)
        {
            sb.Append($",{alternate.Item1},{alternate.Item2}");
        }
        return sb.ToString();
    }

    public void MissedFrame()
    {
        ++MissedFrames;
    }
}