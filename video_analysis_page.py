"""
Video Analysis Page for DriveWise Dashboard

Streamlit page for uploading and analyzing dashcam videos
"""

import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import tempfile
import plotly.graph_objects as go
from video_analyzer import VideoAnalyzer

def create_speed_timeline(speed_data, events, fps):
    """Create interactive speed timeline with event markers"""
    fig = go.Figure()
    
    # Time axis (in seconds)
    time_axis = [i / fps for i in range(len(speed_data))]
    
    # Speed line
    fig.add_trace(go.Scatter(
        x=time_axis,
        y=speed_data,
        name='Speed',
        line=dict(color='#3498db', width=2),
        mode='lines'
    ))
    
    # Event markers
    event_colors = {
        'harsh_acceleration': '#e74c3c',
        'harsh_braking': '#e67e22',
        'lane_changes': '#f39c12',
        'erratic_steering': '#9b59b6'
    }
    
    event_names = {
        'harsh_acceleration': 'Harsh Acceleration',
        'harsh_braking': 'Harsh Braking',
        'lane_changes': 'Lane Change',
        'erratic_steering': 'Erratic Steering'
    }
    
    for event_type, indices in events.items():
        if indices:
            event_times = [i / fps for i in indices]
            event_speeds = [speed_data[min(i, len(speed_data)-1)] for i in indices]
            
            fig.add_trace(go.Scatter(
                x=event_times,
                y=event_speeds,
                name=event_names.get(event_type, event_type),
                mode='markers',
                marker=dict(
                    size=12,
                    color=event_colors.get(event_type, '#95a5a6'),
                    symbol='x',
                    line=dict(width=2)
                )
            ))
    
    fig.update_layout(
        title='Speed and Events Timeline',
        xaxis_title='Time (seconds)',
        yaxis_title='Speed (relative units)',
        hovermode='x unified',
        height=400,
        template='plotly_white'
    )
    
    return fig

def create_event_summary_chart(events):
    """Create bar chart of event counts"""
    event_names = {
        'harsh_acceleration': 'Harsh Acceleration',
        'harsh_braking': 'Harsh Braking',
        'lane_changes': 'Lane Changes',
        'erratic_steering': 'Erratic Steering'
    }
    
    event_counts = {event_names[k]: len(v) for k, v in events.items()}
    
    fig = go.Figure(data=[
        go.Bar(
            x=list(event_counts.keys()),
            y=list(event_counts.values()),
            marker_color=['#e74c3c', '#e67e22', '#f39c12', '#9b59b6']
        )
    ])
    
    fig.update_layout(
        title='Event Summary',
        xaxis_title='Event Type',
        yaxis_title='Count',
        height=300,
        template='plotly_white'
    )
    
    return fig

def render_video_analysis_page():
    """Render the video analysis page"""
    st.title("🎥 Video Analysis - Vehicle Dynamics")
    st.markdown("Upload a dashcam video to analyze vehicle dynamics and driving behavior")
    st.markdown("---")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload Dashcam Video",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video file from your dashcam or phone"
    )
    
    if uploaded_file is not None:
        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name
        
        # Display video info
        st.success(f"✅ Video uploaded: {uploaded_file.name}")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📹 Video Preview")
            st.video(video_path)
        
        with col2:
            st.subheader("⚙️ Analysis Settings")
            
            # Analysis options
            analyze_motion = st.checkbox("Analyze Vehicle Motion", value=True)
            analyze_speed = st.checkbox("Estimate Speed", value=True)
            detect_maneuvers = st.checkbox("Detect Harsh Maneuvers", value=True)
            
            # Start analysis button
            if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
                analyze_video(video_path, analyze_motion, analyze_speed, detect_maneuvers)

def analyze_video(video_path, analyze_motion, analyze_speed, detect_maneuvers):
    """Analyze uploaded video"""
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    def update_progress(message, progress):
        status_text.text(message)
        progress_bar.progress(progress)
    
    try:
        # Initialize analyzer
        analyzer = VideoAnalyzer()
        
        # Run analysis
        results = analyzer.analyze_video(video_path, progress_callback=update_progress)
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        # Display results
        display_results(results, analyzer)
        
    except Exception as e:
        st.error(f"❌ Error during analysis: {e}")
        import traceback
        st.code(traceback.format_exc())

def display_results(results, analyzer):
    """Display analysis results"""
    
    st.markdown("---")
    st.header("📊 Analysis Results")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Duration",
            f"{results['metadata']['duration']:.1f}s"
        )
    
    with col2:
        st.metric(
            "Avg Speed",
            f"{results['avg_speed']:.1f}",
            help="Relative speed units"
        )
    
    with col3:
        st.metric(
            "Max Speed",
            f"{results['max_speed']:.1f}",
            help="Relative speed units"
        )
    
    with col4:
        risk_score = analyzer.calculate_risk_score(results)
        risk_color = "🟢" if risk_score < 30 else "🟡" if risk_score < 60 else "🟠" if risk_score < 80 else "🔴"
        st.metric(
            "Risk Score",
            f"{risk_color} {risk_score}/100"
        )
    
    # Event counts
    st.subheader("🚨 Detected Events")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Harsh Acceleration",
            len(results['harsh_acceleration']),
            delta=None,
            delta_color="inverse"
        )
    
    with col2:
        st.metric(
            "Harsh Braking",
            len(results['harsh_braking']),
            delta=None,
            delta_color="inverse"
        )
    
    with col3:
        st.metric(
            "Lane Changes",
            len(results['lane_changes']),
            delta=None,
            delta_color="inverse"
        )
    
    with col4:
        st.metric(
            "Erratic Steering",
            len(results['erratic_steering']),
            delta=None,
            delta_color="inverse"
        )
    
    # Speed timeline
    st.subheader("📈 Speed & Events Timeline")
    
    events = {
        'harsh_acceleration': results['harsh_acceleration'],
        'harsh_braking': results['harsh_braking'],
        'lane_changes': results['lane_changes'],
        'erratic_steering': results['erratic_steering']
    }
    
    fps = results['metadata']['fps'] / 2  # Adjusted for sample rate
    timeline_fig = create_speed_timeline(results['speed_data'], events, fps)
    st.plotly_chart(timeline_fig, use_container_width=True)
    
    # Event summary chart
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Event Summary")
        summary_fig = create_event_summary_chart(events)
        st.plotly_chart(summary_fig, use_container_width=True)
    
    with col2:
        st.subheader("💡 Recommendations")
        
        total_events = results['total_events']
        
        if total_events == 0:
            st.success("✅ Excellent driving! No harsh maneuvers detected.")
        elif total_events < 5:
            st.info("ℹ️ Good driving with minor issues:")
            if results['harsh_acceleration']:
                st.write("- Avoid sudden acceleration")
            if results['harsh_braking']:
                st.write("- Maintain safe following distance")
            if results['lane_changes']:
                st.write("- Signal before lane changes")
        else:
            st.warning("⚠️ Driving needs improvement:")
            st.write("- Reduce harsh acceleration and braking")
            st.write("- Maintain smooth steering")
            st.write("- Keep safe following distance")
            st.write("- Avoid aggressive driving")
    
    # Detailed event list
    with st.expander("📋 Detailed Event List"):
        if results['harsh_acceleration']:
            st.write(f"**Harsh Acceleration Events:** {len(results['harsh_acceleration'])}")
            st.write(f"Timestamps: {[f'{i/fps:.1f}s' for i in results['harsh_acceleration'][:10]]}")
        
        if results['harsh_braking']:
            st.write(f"**Harsh Braking Events:** {len(results['harsh_braking'])}")
            st.write(f"Timestamps: {[f'{i/fps:.1f}s' for i in results['harsh_braking'][:10]]}")
        
        if results['lane_changes']:
            st.write(f"**Lane Change Events:** {len(results['lane_changes'])}")
            st.write(f"Timestamps: {[f'{i/fps:.1f}s' for i in results['lane_changes'][:10]]}")
        
        if results['erratic_steering']:
            st.write(f"**Erratic Steering Events:** {len(results['erratic_steering'])}")
            st.write(f"Timestamps: {[f'{i/fps:.1f}s' for i in results['erratic_steering'][:10]]}")
